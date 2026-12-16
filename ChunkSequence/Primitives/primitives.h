// primitives.h -- the eager primitives.  Each reads its input from the SSDs
// and, if it returns a sequence, writes the result back under `result_prefix`.
//
//   map  reduce  scan  filter          as in parlay
//   flat_map  flat_tabulate            flatten(map(..)) / flatten(tabulate(..))
//   pack  pack_if  pack_value          keep elements by flag or predicate
//   find_if                            index of the first match (n if none)
//   histogram_by_index                 counts per bucket
//   partition                          k-way split in one read pass
//   flatten                            concatenate sequences (metadata only)
//   materialize                        read a sequence into DRAM
//   reverse                            in place
//
// Chain several of these and every intermediate goes to disk and back; the
// versions in delayed.h fuse the chain into one pass instead.

#ifndef PLAID_PRIMITIVES_H
#define PLAID_PRIMITIVES_H

#include <fcntl.h>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "ChunkSequence/Primitives/delayed.h"
#include "ChunkSequence/Primitives/internal/engine.h"
#include "absl/log/check.h"
#include "configs.h"
#include "parlay/sequence.h"
#include "utils/file_utils.h"

// ============================================================================
// map
// ============================================================================

namespace plaid {

/**
 * Apply f to every element across all chunks in seq, writing the results back
 * out as an index-ordered chunk_seq (out.chunks[i].index == i), so results are
 * directly chainable.
 *
 * Implemented as a thin body on ExternalTransform: each input chunk is mapped
 * into one or more output blocks.  When sizeof(R) > sizeof(T) an input chunk's
 * n elements may not fit in one output block, so up to FANOUT output blocks are
 * emitted per input; ExternalTransform sorts + densifies the emitted indices.
 *
 * Relies on the input's index-ordered invariant (seq.chunks[i].index == i).
 *
 * @tparam T  Input element type.
 * @tparam R  Output element type (defaults to T).
 */
template <typename T, typename R = T, typename F>
chunk_seq map(const chunk_seq& seq, const std::string& result_prefix, F f) {
  // Worst-case output blocks per input chunk: an input chunk holds at most
  // CHUNK_SIZE/sizeof(T) elements, each becoming one R; an output block holds
  // CHUNK_SIZE/sizeof(R).  ceil(sizeof(R)/sizeof(T)) bounds the ratio.
  constexpr size_t FANOUT = (sizeof(R) + sizeof(T) - 1) / sizeof(T);

  return ExternalTransform<T, R>(
      seq, result_prefix,
      [f](const T* in, size_t n, size_t index, const ChunkEmitter<R>& emit) {
        const size_t cap = emit.out_cap();
        size_t produced = 0, sub = 0;
        // do/while so empty input chunks (n == 0) still emit one empty
        // output chunk, preserving the chunk-for-chunk structure.
        do {
          const size_t cnt = std::min(cap, n - produced);
          R* out = emit.alloc();
          for (size_t i = 0; i < cnt; i++) out[i] = f(in[produced + i]);
          memset((char*)out + cnt * sizeof(R), 0, CHUNK_SIZE - cnt * sizeof(R));
          emit.emit(out, cnt, index * FANOUT + sub);
          produced += cnt;
          sub++;
        } while (produced < n);
      },
      /*max_out_per_input=*/FANOUT);
}

}  // namespace plaid

// ============================================================================
// reduce
// ============================================================================

namespace plaid {

/**
 * Reduce all elements across every chunk in seq using a parlay-compatible
 * monoid (monoid.identity, monoid(a, b)).
 *
 * Each parlay worker accumulates a local partial via RemoveWorker, then
 * parlay::reduce combines the per-worker results with the same monoid.
 *
 * @tparam T       Element type stored in the chunks.
 * @tparam R       Accumulator type (defaults to T).
 * @tparam Monoid  Type providing identity and operator()(R, T) -> R.
 */
template <typename T, typename R = T, typename Monoid>
R reduce(const chunk_seq& seq, Monoid monoid) {
  auto locals = RemoveWorker<T>(seq, /*reader_threads=*/10,
                                [&](ChunkSequenceReader<T>& reader) {
                                  R local = monoid.identity;
                                  while (true) {
                                    auto [ptr, n, _] = reader.Poll();
                                    if (ptr == nullptr) break;
                                    for (size_t i = 0; i < n; i++)
                                      local = monoid(local, ptr[i]);
                                    reader.allocator.Free(ptr);
                                  }
                                  return local;
                                });
  return parlay::reduce(locals, monoid);
}

}  // namespace plaid

// ============================================================================
// scan
// ============================================================================

namespace plaid {

/**
 * Exclusive prefix scan of seq under a parlay-compatible monoid
 * (monoid.identity, monoid(a, b)): out[i] = monoid(in[0], …, in[i-1]), with
 * out[0] = monoid.identity.  Returns {result_seq, total} where total is the
 * grand reduction (the parlay scan convention).
 *
 * Out-of-core two-level (block) scan.  There is one accumulator per chunk, so
 * the O(c) block-sum array fits in DRAM:
 *   1. Pass 1 (RemoveWorker): reduce each chunk independently into
 *      chunk_sums[chunk_idx].
 *   2. Sequential exclusive prefix over chunk_sums -> offset[i] (the seed for
 *      chunk i); the running accumulator after the last chunk is the total.
 *   3. Pass 2 (ExternalTransform): re-read each chunk and run a sequential
 *      exclusive scan seeded with offset[chunk_idx], emitting the result.
 *
 * The output preserves the index-ordered invariant (out.chunks[i].index == i).
 *
 * @tparam T       Input element type.
 * @tparam R       Output/accumulator element type (defaults to T).
 * @tparam Monoid  Type providing identity and operator()(R, T) -> R.
 */
template <typename T, typename R = T, typename Monoid>
std::pair<chunk_seq, R> scan(const chunk_seq& seq,
                             const std::string& result_prefix, Monoid monoid) {
  const size_t n_chunks = seq.chunks.size();

  // ── pass 1: per-chunk reductions into chunk_sums[chunk_idx] ───────────────
  std::vector<R> chunk_sums(n_chunks);
  RemoveWorker<T>(seq, /*reader_threads=*/10,
                  [&](ChunkSequenceReader<T>& reader) {
                    while (true) {
                      auto [ptr, n, chunk_idx] = reader.Poll();
                      if (ptr == nullptr) break;
                      R local = monoid.identity;
                      for (size_t i = 0; i < n; i++)
                        local = monoid(local, ptr[i]);
                      chunk_sums[chunk_idx] = local;
                      reader.allocator.Free(ptr);
                    }
                    return 0;  // side-effect worker; result unused
                  });

  // ── step 2: exclusive prefix over chunk sums (sequential, O(c) in RAM) ────
  std::vector<R> offset(n_chunks);
  R total = monoid.identity;
  {
    R run = monoid.identity;
    for (size_t i = 0; i < n_chunks; i++) {
      offset[i] = run;
      run = monoid(run, chunk_sums[i]);
    }
    total = run;
  }

  // ── pass 2: seeded exclusive scan within each chunk, write out ────────────
  // Scan preserves length, so (as in map) an input chunk may span FANOUT
  // output blocks when sizeof(R) > sizeof(T); the running accumulator carries
  // across those sub-blocks.
  constexpr size_t FANOUT = (sizeof(R) + sizeof(T) - 1) / sizeof(T);

  chunk_seq result = ExternalTransform<T, R>(
      seq, result_prefix,
      [&monoid, &offset](const T* in, size_t n, size_t index,
                         const ChunkEmitter<R>& emit) {
        const size_t cap = emit.out_cap();
        R run = offset[index];
        size_t produced = 0, sub = 0;
        do {
          const size_t cnt = std::min(cap, n - produced);
          R* out = emit.alloc();
          for (size_t i = 0; i < cnt; i++) {
            out[i] = run;
            run = monoid(run, in[produced + i]);
          }
          memset((char*)out + cnt * sizeof(R), 0, CHUNK_SIZE - cnt * sizeof(R));
          emit.emit(out, cnt, index * FANOUT + sub);
          produced += cnt;
          sub++;
        } while (produced < n);
      },
      /*max_out_per_input=*/FANOUT);

  return {std::move(result), total};
}

}  // namespace plaid

// ============================================================================
// filter
// ============================================================================

namespace plaid {

/**
 * Filter every element across all chunks in seq, writing survivors as a tightly
 * packed, index-ordered chunk_seq (all output chunks but the last hold exactly
 * ELEMS_PER_CHUNK elements).  Element order is preserved.
 *
 * A thin producer on top of the streaming dense-pack driver (DensePackStream,
 * halo=0): the driver owns the persistent reader and the carry/scatter packing;
 * per chunk we copy survivors into a run in logical order.
 *
 * @tparam T  Element type (must match the type stored in the chunk_seq).
 * @tparam F  Predicate type; must be callable as bool(T).
 */
template <typename T, typename F>
chunk_seq filter(const chunk_seq& seq, const std::string& result_prefix,
                 F pred) {
  if (seq.chunks.empty()) return {};

  return DensePackStream<T, T>(seq, result_prefix, /*halo=*/0,
                               [pred](const T* buf, size_t n, uint64_t /*gpos*/,
                                      const T* /*halo*/, size_t /*halo_n*/) {
                                 parlay::sequence<T> out;
                                 for (size_t j = 0; j < n; j++)
                                   if (pred(buf[j])) out.push_back(buf[j]);
                                 return out;
                               });
}

}  // namespace plaid

// ============================================================================
// flat_tabulate
// ============================================================================

namespace plaid {
namespace detail {

/**
 * A produced batch for flat_tabulate: owns the per-virtual-chunk result
 * sequences.  run(b) reads results[b].data() from the settled Batch, which is
 * move-stable (the outer vector's element storage is heap-allocated), so the
 * pointer is valid even when parlay::sequence uses its small-buffer form.
 */
template <typename R>
struct FlatBatch {
  std::vector<parlay::sequence<R>> results;
  size_t size() const { return results.size(); }
  DensePackRun<R> run(size_t b) const {
    return {results[b].data(), results[b].size()};
  }
};

}  // namespace detail

/**
 * Out-of-core analogue of parlay::flatten(parlay::tabulate(num_chunks, f)).
 * The generative sibling of flat_map, which maps over a
 * stored input chunk_seq instead of an index range.
 *
 * Divides [0, n) into virtual chunks of size epct = CHUNK_SIZE / sizeof(R),
 * calling f(start, end) once per chunk in parallel.  f must return a
 * parlay::sequence<R> of that range's survivors in order.  Results are packed
 * densely (via DensePack) into an index-ordered chunk_seq.
 *
 * @tparam R  Output element type.
 * @tparam F  Callable: (size_t start, size_t end) -> parlay::sequence<R>
 */
template <typename R, typename F>
chunk_seq flat_tabulate(size_t n, const std::string& result_prefix, F f) {
  if (n == 0) return {};

  const size_t epct = CHUNK_SIZE / sizeof(R);
  const size_t num_virtual = (n + epct - 1) / epct;

  return DensePack<R>(num_virtual, result_prefix,
                      [&, n, epct](size_t base, size_t batch_n) {
                        detail::FlatBatch<R> batch;
                        batch.results.resize(batch_n);
                        // Virtual chunks are produced in index order (no reader
                        // completion scrambling), so no sort is needed before
                        // packing.
                        parlay::parallel_for(
                            0, batch_n,
                            [&](size_t i) {
                              const size_t ci = base + i;
                              const size_t start = ci * epct;
                              const size_t end = std::min(start + epct, n);
                              batch.results[i] = f(start, end);
                            },
                            /*granularity=*/1);
                        return batch;
                      });
}

}  // namespace plaid

// ============================================================================
// flat_map
// ============================================================================

namespace plaid {

/**
 * Out-of-core analogue of parlay::flatten(parlay::map(seq, f)) with an optional
 * forward halo: the stored-input sibling of flat_tabulate (which generates
 * its input from an index range).
 *
 * Streams `seq` chunk-by-chunk off one persistent reader and calls f on each in
 * parallel (via DensePackStream), packing the returned per-chunk sequences
 * densely into an index-ordered chunk_seq.  Each call receives, besides its own
 * chunk, a read-only view of the following chunk's first `halo` elements — the
 * "forward halo" — so a body can catch events that straddle a chunk boundary
 * (e.g. a pattern match that starts in this chunk and finishes in the next).
 * The halo is the next chunk's head as delivered by the *same* streaming reader
 * (no separate seam read); a chunk's compute simply waits until both it and its
 * right neighbor have landed.  `halo == 0` gives a plain per-chunk flat-map
 * with no neighbor access.
 *
 * The body must report only outputs "belonging to" its own chunk — i.e. events
 * whose logical start falls in [global_start, global_start + n) — so the halo
 * is used purely as lookahead and no output is double-counted.
 *
 * Requires halo < CHUNK_SIZE/sizeof(T) (the halo is satisfiable from the single
 * next chunk) and a dense input (every chunk but the last full — the library
 * invariant), so only the final chunk can be short.  At the very last chunk of
 * the sequence the halo is empty (halo_n == 0, halo may be nullptr).
 *
 * @tparam T  Input element type (must match the chunk_seq).
 * @tparam R  Output element type (sizeof(R) <= 8, the DensePack on-disk limit).
 * @tparam F  Callable: (const T* data, size_t n, uint64_t global_start,
 *             const T* halo, size_t halo_n) -> parlay::sequence<R>
 */
template <typename T, typename R, typename F>
chunk_seq flat_map(const chunk_seq& seq, const std::string& result_prefix,
                   size_t halo, F f) {
  if (seq.chunks.empty()) return {};
  CHECK(halo < CHUNK_SIZE / sizeof(T))
      << "flat_map: halo must be smaller than one chunk";

  // Thin producer over the streaming dense-pack driver: it owns the persistent
  // reader, sources each chunk's halo from the next chunk in the same stream,
  // and packs the emitted runs.  `f` is the per-chunk body verbatim.
  return DensePackStream<T, R>(seq, result_prefix, halo, f);
}

/**
 * Elementwise sibling of the chunk-buffer flat_map above: the literal
 * out-of-core analogue of parlay::flatten(parlay::map(seq, f)) -- the
 * stored-input counterpart to flat_tabulate (which generates its input
 * from an index range instead of reading a chunk_seq).
 *
 * Streams `seq` chunk-by-chunk (via DensePackStream, no halo -- an
 * elementwise mapping never needs cross-chunk lookahead) and calls f on each
 * element in logical order, concatenating every element's (possibly
 * variable-length, possibly empty) result into that chunk's output run before
 * dense-packing.
 *
 * @tparam T  Input element type (must match the chunk_seq).
 * @tparam R  Output element type (sizeof(R) <= 8, the DensePack on-disk limit).
 * @tparam F  Callable: T -> parlay::sequence<R>
 */
template <typename T, typename R, typename F>
chunk_seq flat_map(const chunk_seq& seq, const std::string& result_prefix,
                   F f) {
  if (seq.chunks.empty()) return {};
  return DensePackStream<T, R>(seq, result_prefix, /*halo=*/0,
                               [f](const T* buf, size_t n, uint64_t /*gpos*/,
                                   const T* /*halo*/, size_t /*halo_n*/) {
                                 parlay::sequence<R> out;
                                 for (size_t j = 0; j < n; j++) {
                                   auto r = f(buf[j]);
                                   for (auto&& x : r)
                                     out.push_back(std::move(x));
                                 }
                                 return out;
                               });
}

}  // namespace plaid

// ============================================================================
// pack / pack_if / pack_value
// ============================================================================

namespace plaid {

namespace detail {

/**
 * A produced batch for pack: owns the reader-pool buffers holding this
 * batch's survivors (compacted in place) and frees them back to the pool when
 * destroyed.  run(b) reads pointers from the settled Batch, so they stay valid
 * throughout the DensePack batch.
 */
template <typename T>
struct PackBatch {
  std::unique_ptr<ChunkSequenceReader<T>> reader;  // keeps the pool alive
  std::vector<T*> bufs;        // one per virtual chunk, index-sorted order
  std::vector<size_t> counts;  // survivors in each buf

  PackBatch() = default;
  PackBatch(PackBatch&&) = default;
  PackBatch& operator=(PackBatch&&) = default;
  PackBatch(const PackBatch&) = delete;
  PackBatch& operator=(const PackBatch&) = delete;
  ~PackBatch() {
    if (reader)
      for (T* b : bufs) reader->allocator.Free(b);
  }

  size_t size() const { return bufs.size(); }
  DensePackRun<T> run(size_t b) const { return {bufs[b], counts[b]}; }
};

}  // namespace detail

/**
 * Pack every element across all chunks in seq for which the corresponding flag
 * in boolean_seq is true, writing survivors as a tightly packed, index-ordered
 * chunk_seq (all output chunks but the last hold exactly ELEMS_PER_CHUNK
 * elements).  Element order is preserved.
 *
 * boolean_seq is a single flat boolean over every element of the sequence, in
 * logical (index) order: boolean_seq[g] gates the g-th element of seq, where g
 * runs across chunk boundaries (chunk 0's elements first, then chunk 1's, ...).
 * Its length must equal the total element count of seq.
 *
 * A thin producer on top of DensePack: each batch reads its index-contiguous
 * slice with its own reader, sorts by index (the reader is unordered), and
 * compacts survivors to the front of each buffer in parallel.  DensePack owns
 * the carry/prefix-sum/scatter packing and the writer.
 *
 * @tparam T  Element type (must match the type stored in the chunk_seq).
 */
template <typename T>
chunk_seq pack(const chunk_seq& seq, const std::string& result_prefix,
               const parlay::sequence<bool>& boolean_seq) {
  const size_t n_in = seq.chunks.size();
  if (n_in == 0) return {};

  // Global element offset of the first element of each chunk, in index order.
  // chunk.used is a byte count, so divide by sizeof(T) to get elements.
  // elem_offset[c] = number of elements in chunks[0 .. c-1].
  std::vector<size_t> elem_offset(n_in);
  size_t acc = 0;
  for (size_t c = 0; c < n_in; c++) {
    elem_offset[c] = acc;
    acc += seq.chunks[c].used / sizeof(T);
  }

  return DensePack<T>(n_in, result_prefix, [&](size_t base, size_t batch_n) {
    // Read this batch's contiguous slice [base, base+batch_n) with its
    // own reader, so completions can only belong to this batch.
    chunk_seq sub;
    sub.chunks.assign(seq.chunks.begin() + base,
                      seq.chunks.begin() + base + batch_n);
    auto reader = std::make_unique<ChunkSequenceReader<T>>();
    reader->PrepChunks(sub);
    reader->Start(5, 32, 16);

    struct FC {
      T* buf;
      size_t n;
      size_t idx;
    };
    std::vector<FC> fc(batch_n);
    for (size_t i = 0; i < batch_n; i++) {
      auto [ptr, n, cidx] = reader->Poll();
      fc[i] = {ptr, n, cidx};
    }
    // Restore logical order before packing.
    std::sort(fc.begin(), fc.end(),
              [](const FC& a, const FC& b) { return a.idx < b.idx; });

    // Compact survivors to the front of each buffer, in parallel.
    detail::PackBatch<T> batch;
    batch.reader = std::move(reader);
    batch.bufs.resize(batch_n);
    batch.counts.resize(batch_n);
    parlay::parallel_for(
        0, batch_n,
        [&](size_t b) {
          T* buf = fc[b].buf;
          const size_t n = fc[b].n;
          // fc[b].idx is the global chunk index; its elements map to the
          // slice of boolean_seq starting at this offset.
          const size_t g0 = elem_offset[fc[b].idx];
          size_t s = 0;
          for (size_t j = 0; j < n; j++)
            if (boolean_seq[g0 + j]) buf[s++] = buf[j];
          batch.bufs[b] = buf;
          batch.counts[b] = s;
        },
        /*granularity=*/1);

    return batch;
  });
}

/**
 * Overload of pack whose selector lives out-of-core: instead of a DRAM
 * parlay::sequence<bool> spanning every element, the flags are themselves a
 * chunk_seq of bool that is *chunk-parallel* to seq — same number of chunks,
 * and flag_seq.chunks[i] gates seq.chunks[i] element-for-element (identical
 * per-chunk element counts, index-aligned).  This is exactly the shape produced
 * by a map<_, bool>(seq, ...) (or any transform that preserves seq's
 * chunking), so callers never have to materialize an n-element boolean in DRAM.
 *
 * Semantics are otherwise identical to the parlay::sequence<bool> overload:
 * survivors are written tightly packed and index-ordered, element order
 * preserved.
 *
 * A thin producer on top of DensePack, like the other overload, except each
 * batch reads *two* index-contiguous slices — the data slice from seq and its
 * parallel flag slice from flag_seq — each with its own reader.  The flag
 * buffers are consumed during compaction, so they are freed back to their pool
 * as soon as the batch is compacted (only the data buffers must outlive the
 * producer, since DensePack reads them via run(b)).
 *
 * @tparam T  Element type stored in seq (flag_seq stores bool).
 */
template <typename T>
chunk_seq pack(const chunk_seq& seq, const std::string& result_prefix,
               const chunk_seq& flag_seq) {
  const size_t n_in = seq.chunks.size();
  if (n_in == 0) return {};
  // flag_seq must be chunk-parallel to seq (one flag chunk per data chunk).
  assert(flag_seq.chunks.size() == n_in &&
         "flag_seq must have the same chunk count as seq");

  return DensePack<T>(n_in, result_prefix, [&](size_t base, size_t batch_n) {
    // Read this batch's data slice and its parallel flag slice, each
    // with its own reader so completions can only belong to this batch.
    chunk_seq data_sub, flag_sub;
    data_sub.chunks.assign(seq.chunks.begin() + base,
                           seq.chunks.begin() + base + batch_n);
    flag_sub.chunks.assign(flag_seq.chunks.begin() + base,
                           flag_seq.chunks.begin() + base + batch_n);

    auto reader = std::make_unique<ChunkSequenceReader<T>>();
    reader->PrepChunks(data_sub);
    reader->Start(5, 32, 16);

    // The flag reader is drained within this producer, so it may be a
    // local that is destroyed at scope exit (after its buffers are
    // freed), unlike the data reader which the batch must keep alive.
    ChunkSequenceReader<bool> flag_reader;
    flag_reader.PrepChunks(flag_sub);
    flag_reader.Start(5, 32, 16);

    struct FC {
      T* buf;
      size_t n;
      size_t idx;
    };
    std::vector<FC> fc(batch_n);
    for (size_t i = 0; i < batch_n; i++) {
      auto [ptr, n, cidx] = reader->Poll();
      fc[i] = {ptr, n, cidx};
    }
    // Restore logical order before packing.
    std::sort(fc.begin(), fc.end(),
              [](const FC& a, const FC& b) { return a.idx < b.idx; });

    struct BC {
      bool* buf;
      size_t n;
      size_t idx;
    };
    std::vector<BC> bc(batch_n);
    for (size_t i = 0; i < batch_n; i++) {
      auto [ptr, n, cidx] = flag_reader.Poll();
      bc[i] = {ptr, n, cidx};
    }
    std::sort(bc.begin(), bc.end(),
              [](const BC& a, const BC& b) { return a.idx < b.idx; });

    // Compact survivors to the front of each data buffer, in parallel,
    // gated by the same-index flag buffer.  Both slices cover exactly
    // the index range [base, base+batch_n), so after sorting each by
    // index, position b lines up in both.
    detail::PackBatch<T> batch;
    batch.reader = std::move(reader);
    batch.bufs.resize(batch_n);
    batch.counts.resize(batch_n);
    parlay::parallel_for(
        0, batch_n,
        [&](size_t b) {
          assert(fc[b].idx == bc[b].idx &&
                 "flag chunk not aligned to data chunk");
          assert(bc[b].n >= fc[b].n && "flag chunk shorter than data chunk");
          T* buf = fc[b].buf;
          const bool* flag = bc[b].buf;
          const size_t n = fc[b].n;
          size_t s = 0;
          for (size_t j = 0; j < n; j++)
            if (flag[j]) buf[s++] = buf[j];
          batch.bufs[b] = buf;
          batch.counts[b] = s;
        },
        /*granularity=*/1);

    // Flag buffers are fully consumed; return them to their pool before
    // flag_reader is destroyed at scope exit.
    for (const auto& e : bc) flag_reader.allocator.Free(e.buf);

    return batch;
  });
}

/**
 * Like the chunk-parallel pack overload, but the gate is a predicate evaluated
 * against a chunk-parallel selector of arbitrary type U rather than a
 * precomputed bool chunk_seq.  keep_seq must be chunk-parallel to seq (one
 * selector chunk per data chunk, identical per-chunk element counts, index
 * aligned); element g of seq survives iff pred(keep_seq[g]) is true.
 *
 * This exists to fuse "map to a flag, force the flag to disk, then pack by it"
 * into a single pass: callers that already hold a chunk-parallel selector on
 * SSD (e.g. bucket ids from map) can pack directly on `pred(id) == ...`
 * without materializing an intermediate bool chunk_seq — saving a full read of
 * the selector, a full write of the flags, and a full read of the flags.
 *
 * @tparam T     Element type stored in seq.
 * @tparam U     Element type stored in keep_seq (the selector).
 * @tparam Pred  Callable U -> bool.
 */
template <typename T, typename U, typename Pred>
chunk_seq pack_if(const chunk_seq& seq, const std::string& result_prefix,
                  const chunk_seq& keep_seq, Pred pred) {
  const size_t n_in = seq.chunks.size();
  if (n_in == 0) return {};
  // keep_seq must be chunk-parallel to seq (one selector chunk per data chunk).
  assert(keep_seq.chunks.size() == n_in &&
         "keep_seq must have the same chunk count as seq");

  return DensePack<T>(n_in, result_prefix, [&](size_t base, size_t batch_n) {
    // Read this batch's data slice and its parallel selector slice, each
    // with its own reader so completions can only belong to this batch.
    chunk_seq data_sub, keep_sub;
    data_sub.chunks.assign(seq.chunks.begin() + base,
                           seq.chunks.begin() + base + batch_n);
    keep_sub.chunks.assign(keep_seq.chunks.begin() + base,
                           keep_seq.chunks.begin() + base + batch_n);

    auto reader = std::make_unique<ChunkSequenceReader<T>>();
    reader->PrepChunks(data_sub);
    reader->Start(5, 32, 16);

    // The selector reader is drained within this producer, so it may be
    // a local destroyed at scope exit (after its buffers are freed),
    // unlike the data reader which the batch must keep alive.
    ChunkSequenceReader<U> keep_reader;
    keep_reader.PrepChunks(keep_sub);
    keep_reader.Start(5, 32, 16);

    struct FC {
      T* buf;
      size_t n;
      size_t idx;
    };
    std::vector<FC> fc(batch_n);
    for (size_t i = 0; i < batch_n; i++) {
      auto [ptr, n, cidx] = reader->Poll();
      fc[i] = {ptr, n, cidx};
    }
    // Restore logical order before packing.
    std::sort(fc.begin(), fc.end(),
              [](const FC& a, const FC& b) { return a.idx < b.idx; });

    struct KC {
      U* buf;
      size_t n;
      size_t idx;
    };
    std::vector<KC> kc(batch_n);
    for (size_t i = 0; i < batch_n; i++) {
      auto [ptr, n, cidx] = keep_reader.Poll();
      kc[i] = {ptr, n, cidx};
    }
    std::sort(kc.begin(), kc.end(),
              [](const KC& a, const KC& b) { return a.idx < b.idx; });

    // Compact survivors to the front of each data buffer, in parallel,
    // gated by pred() over the same-index selector buffer.  Both slices
    // cover the index range [base, base+batch_n), so after sorting each
    // by index, position b lines up in both.
    detail::PackBatch<T> batch;
    batch.reader = std::move(reader);
    batch.bufs.resize(batch_n);
    batch.counts.resize(batch_n);
    parlay::parallel_for(
        0, batch_n,
        [&](size_t b) {
          assert(fc[b].idx == kc[b].idx &&
                 "selector chunk not aligned to data chunk");
          assert(kc[b].n >= fc[b].n &&
                 "selector chunk shorter than data chunk");
          T* buf = fc[b].buf;
          const U* keep = kc[b].buf;
          const size_t n = fc[b].n;
          size_t s = 0;
          for (size_t j = 0; j < n; j++)
            if (pred(keep[j])) buf[s++] = buf[j];
          batch.bufs[b] = buf;
          batch.counts[b] = s;
        },
        /*granularity=*/1);

    // Selector buffers are fully consumed; return them to their pool
    // before keep_reader is destroyed at scope exit.
    for (const auto& e : kc) keep_reader.allocator.Free(e.buf);

    return batch;
  });
}

/**
 * Value-predicate pack: keep every element g of seq for which pred(seq[g]) is
 * true, writing survivors tightly packed and index-ordered (element order
 * preserved).  Unlike the other overloads there is no selector at all --
 * neither a DRAM boolean nor a chunk-parallel keep_seq on disk -- the predicate
 * is evaluated directly against each data element.
 *
 * This is the scalable "pack by a property of the value" primitive: callers
 * that would otherwise map values to a flag/id sequence, force it to disk, then
 * pack by it can instead pack in a single read pass, recomputing the (cheap)
 * property inline.  It reads only seq -- no selector read, no flag write, and
 * no n-element boolean in DRAM.
 *
 * A thin producer on top of DensePack, like the other overloads.
 *
 * @tparam T     Element type stored in seq.
 * @tparam Pred  Callable T -> bool.
 */
template <typename T, typename Pred>
chunk_seq pack_value(const chunk_seq& seq, const std::string& result_prefix,
                     Pred pred) {
  const size_t n_in = seq.chunks.size();
  if (n_in == 0) return {};

  return DensePack<T>(n_in, result_prefix, [&](size_t base, size_t batch_n) {
    // Read this batch's contiguous slice with its own reader, so
    // completions can only belong to this batch.
    chunk_seq sub;
    sub.chunks.assign(seq.chunks.begin() + base,
                      seq.chunks.begin() + base + batch_n);
    auto reader = std::make_unique<ChunkSequenceReader<T>>();
    reader->PrepChunks(sub);
    reader->Start(5, 32, 16);

    struct FC {
      T* buf;
      size_t n;
      size_t idx;
    };
    std::vector<FC> fc(batch_n);
    for (size_t i = 0; i < batch_n; i++) {
      auto [ptr, n, cidx] = reader->Poll();
      fc[i] = {ptr, n, cidx};
    }
    // Restore logical order before packing.
    std::sort(fc.begin(), fc.end(),
              [](const FC& a, const FC& b) { return a.idx < b.idx; });

    // Compact survivors to the front of each buffer, in parallel, gated
    // by pred() over the element itself.
    detail::PackBatch<T> batch;
    batch.reader = std::move(reader);
    batch.bufs.resize(batch_n);
    batch.counts.resize(batch_n);
    parlay::parallel_for(
        0, batch_n,
        [&](size_t b) {
          T* buf = fc[b].buf;
          const size_t n = fc[b].n;
          size_t s = 0;
          for (size_t j = 0; j < n; j++)
            if (pred(buf[j])) buf[s++] = buf[j];
          batch.bufs[b] = buf;
          batch.counts[b] = s;
        },
        /*granularity=*/1);

    return batch;
  });
}

}  // namespace plaid

// ============================================================================
// histogram_by_index
// ============================================================================

namespace plaid {

template <typename T>
parlay::sequence<size_t> histogram_by_index(const chunk_seq& seq,
                                            size_t num_unique) {
  // Each worker counts the chunks it polls into its own array; the arrays are
  // then summed.  Poll() returns nullptr once every chunk has been handed out.
  auto locals = plaid::RemoveWorker<T>(
      seq, /*reader_threads=*/10, [&](ChunkSequenceReader<T>& reader) {
        parlay::sequence<size_t> counts(num_unique, 0);
        while (true) {
          auto [ptr, size, index] = reader.Poll();

          if (ptr == nullptr) break;
          for (size_t k = 0; k < size; k++) {
            counts[ptr[k]]++;
          }
          reader.allocator.Free(ptr);  // lets the next read be issued
        }
        return counts;
      });
  parlay::sequence<size_t> total(num_unique, 0);
  for (auto& counts : locals) {
    for (size_t j = 0; j < num_unique; j++) {
      total[j] += counts[j];
    }
  }
  return total;
}

// Keyed variant: instead of counting a chunk_seq whose elements are already the
// bucket ids, count seq's *values* by key_fn(value) -> bucket index.  This lets
// callers get per-bucket counts straight from the value sequence without first
// materializing an id chunk_seq to disk (no map write pass, no read-back
// of the ids) -- the bucket key is derived on the fly during the single read
// pass.
//
// @tparam T       Element type stored in seq.
// @tparam KeyFn   Callable T -> integral bucket index in [0, num_buckets).
template <typename T, typename KeyFn>
parlay::sequence<size_t> histogram_by_index(const chunk_seq& seq,
                                            size_t num_buckets, KeyFn key_fn) {
  auto locals = plaid::RemoveWorker<T>(
      seq, /*reader_threads=*/10, [&](ChunkSequenceReader<T>& reader) {
        parlay::sequence<size_t> h(num_buckets, 0);
        while (true) {
          auto [ptr, size, index] = reader.Poll();
          if (ptr == nullptr) break;
          for (size_t k = 0; k < size; k++) {
            size_t j = (size_t)key_fn(ptr[k]);
            CHECK(j < num_buckets)
                << "histogram_by_index: bucket id " << j
                << " out of range (num_buckets=" << num_buckets << ")";
            h[j]++;
          }
          reader.allocator.Free(ptr);
        }
        return h;
      });
  parlay::sequence<size_t> total(num_buckets, 0);
  for (auto& h : locals)
    for (size_t j = 0; j < num_buckets; j++) total[j] += h[j];
  return total;
}

}  // namespace plaid

// ============================================================================
// find_if
// ============================================================================

namespace plaid {

/**
 * Return the logical index of the first element (smallest position) across all
 * chunks of seq for which pred is true, or the total element count n if none
 * match (matching parlay::find_if's "not found" convention).
 *
 * Each parlay worker (via RemoveWorker) scans the chunks it is handed, tracking
 * the smallest matching global index it sees; the per-worker minima are then
 * combined.  A chunk's elements start at global position idx * (CHUNK_SIZE /
 * sizeof(T)) because the index-ordered dense invariant means every chunk but
 * the last is full.  Note CHUNK_SIZE / sizeof(T) (not chunk_seq.h's uint64
 * ELEMS_PER_CHUNK), so non-uint64 element types are indexed correctly.
 *
 * @tparam T  Element type stored in the chunks.
 * @tparam F  Predicate type; must be callable as bool(T).
 */
template <typename T, typename F>
size_t find_if(const chunk_seq& seq, F pred) {
  const size_t epct = CHUNK_SIZE / sizeof(T);

  // "Not found" sentinel = total element count.  seq.chunks.size() is the
  // *chunk* count and must not be used here, or every real match collapses to
  // that tiny value.
  size_t n = 0;
  for (const auto& c : seq.chunks) n += c.used / sizeof(T);
  if (n == 0) return 0;

  auto locals = RemoveWorker<T>(
      seq, /*reader_threads=*/10, [&, n, epct](ChunkSequenceReader<T>& reader) {
        size_t best = n;
        while (true) {
          auto [ptr, m, idx] = reader.Poll();
          if (ptr == nullptr) break;
          for (size_t j = 0; j < m; j++) {
            if (pred(ptr[j])) {
              best = std::min(best, idx * epct + j);
              break;  // first match in this chunk is its smallest index
            }
          }
          reader.allocator.Free(ptr);
        }
        return best;
      });

  // Combine per-worker minima (num_workers entries — a trivial sequential min).
  size_t result = n;
  for (size_t v : locals) result = std::min(result, v);
  return result;
}

}  // namespace plaid

// ============================================================================
// partition -- k-way split
// ============================================================================

namespace plaid {

// key_fn may return this to DROP an element (route it to no bucket), so callers
// that only keep some elements (e.g. a filter, or quickhull discarding points
// inside the peak triangle) never pay to copy or write them.
inline constexpr size_t PARTITION_DROP = SIZE_MAX;

/**
 * Split `seq` into `num_buckets` output chunk_seqs in a SINGLE streaming read
 * pass: each element is routed to bucket `key_fn(elem)` (or dropped if that is
 * PARTITION_DROP).  This is the k-way generalization of filter — one
 * filter is `num_buckets == 1` with a keep/drop key_fn — done with **one**
 * long-lived reader and **one** writer instead of k separate filter passes (k
 * reads + k reader/writer setups).  Routing runs across all parlay workers
 * (each polls the shared reader to exhaustion, mirroring
 * reduce/RemoveWorker).
 *
 * INVARIANT: each returned bucket is a valid library chunk_seq — index-ordered
 * and **dense-except-last** (every chunk but the bucket's final one holds
 * exactly CHUNK_SIZE/sizeof(T) elements), exactly like a filter output.  A
 * bucket buffer is flushed only when full; its one short chunk is the last,
 * highest- index one.  Buckets are returned SEPARATELY on purpose: do NOT
 * concatenate them into one sequence — that would drop each bucket's trailing
 * partial chunk into the middle of the sequence, breaking the delayed layer's
 * ELEMS_PER_CHUNK grid (zip alignment) and eager plaid::size.  A
 * caller needing one fused sequence must re-densify (a repack pass /
 * from_chunks), not glue chunk lists.
 *
 * Ordering within a bucket is completion order (the reader is unordered), NOT
 * the input order — callers needing sorted/index order must not rely on it.
 *
 * All buckets share one file per drive under `result_prefix` (each chunk
 * records its own file + offset), so removing the prefix's files frees every
 * bucket.
 *
 * @tparam T       Element type stored in seq.
 * @tparam KeyFn   Callable T -> size_t bucket in [0, num_buckets) or
 * PARTITION_DROP.
 */
template <typename T, typename KeyFn>
std::vector<chunk_seq> partition(const chunk_seq& seq, size_t num_buckets,
                                 const std::string& result_prefix,
                                 KeyFn key_fn) {
  static_assert(CHUNK_SIZE % sizeof(T) == 0,
                "sizeof(T) must divide CHUNK_SIZE for O_DIRECT alignment");
  CHECK(num_buckets > 0) << "partition: num_buckets must be > 0";

  std::vector<chunk_seq> out(num_buckets);
  if (seq.chunks.empty()) return out;

  const size_t ept = CHUNK_SIZE / sizeof(T);
  const size_t num_drives = GetSSDList().size();

  // One output file per drive (shared by all buckets), truncated to clear any
  // stale data from a prior run (the writer opens O_CREAT but not O_TRUNC).
  std::vector<std::string> filenames(num_drives);
  for (size_t d = 0; d < num_drives; d++) {
    filenames[d] = GetFileName(result_prefix, d);
    int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    SYSCALL(fd);
    SYSCALL(close(fd));
  }

  UnorderedWriterConfig wcfg;
  wcfg.num_threads = num_drives;
  wcfg.io_uring_size = 32;
  wcfg.queue_size = 64;
  wcfg.num_files = num_drives;
  UnorderedFileWriter<T> writer;
  writer.Start(filenames, wcfg);

  // One reader for the whole pass; every parlay worker polls it to exhaustion.
  // Its process-wide buffer pool also backs the OUTPUT assembly buffers below,
  // so an emitted chunk is a recycled pool buffer (returned by the writer's
  // deleter after the write lands), never a fresh aligned_alloc.  A fresh
  // aligned_alloc(CHUNK_SIZE) per emitted chunk goes through mmap (>128 KB) and
  // takes the process-wide mmap_sem, which serializes all workers — the same
  // trap to_vector hit — so we must reuse pool buffers instead.
  ChunkSequenceReader<T> reader;
  reader.PrepChunks(seq);
  reader.Start(/*num_threads=*/10, /*queue_depth=*/32, /*max_requests=*/16);
  auto* const alloc = &reader.allocator;

  // Drive/offset assignment + per-bucket chunk-list append.  This is the ONLY
  // lock on the hot path and it is touched just once per FULL chunk (once per
  // ept elements a worker routes to a bucket), so it is uncontended in
  // practice. writer.Push runs OUTSIDE it: a full writer queue then stalls only
  // the one emitting worker, never a shared bucket.
  std::mutex place_mu;
  size_t slot = 0;
  std::vector<size_t> drive_off(num_drives, 0);
  auto emit_chunk = [&](size_t b, T* buf, size_t used) {
    size_t d, base;
    {
      std::lock_guard<std::mutex> lk(place_mu);
      d = slot++ % num_drives;
      base = drive_off[d];
      drive_off[d] += CHUNK_SIZE;
      out[b].chunks.push_back(
          chunk{filenames[d], base, used * sizeof(T), out[b].chunks.size()});
    }
    if (used < ept) memset(buf + used, 0, (ept - used) * sizeof(T));
    // Recycle the buffer back into the reader's pool once the write lands.
    writer.Push(std::shared_ptr<T>(buf, [alloc](T* p) { alloc->Free(p); }), ept,
                d, base);
  };

  // Per-(worker,bucket) PRIVATE current assembly buffer: no shared assembly and
  // no per-bucket lock on the scatter path, so routing scales across all
  // workers like reduce (whose folds are also fully private) rather than
  // serializing ~all workers onto 1-2 bucket mutexes.  A worker only ever
  // touches its own worker_id() slots, and a parlay task runs uninterrupted on
  // one worker, so these need no synchronization.  Buffers are drawn lazily
  // from the pool.
  const size_t W = std::max<size_t>(1, parlay::num_workers());
  std::vector<T*> cur((size_t)W * num_buckets, nullptr);
  std::vector<size_t> cnt((size_t)W * num_buckets, 0);

  parlay::parallel_for(
      0, W,
      [&](size_t) {
        const size_t w = parlay::worker_id();
        while (true) {
          auto [ptr, n, idx] = reader.Poll();
          (void)idx;
          if (ptr == nullptr) break;  // sequence exhausted
          for (size_t k = 0; k < n; k++) {
            const size_t j = key_fn(ptr[k]);
            if (j == PARTITION_DROP) continue;
            CHECK(j < num_buckets)
                << "partition: bucket id " << j
                << " out of range (num_buckets=" << num_buckets << ")";
            const size_t si = w * num_buckets + j;
            if (cur[si] == nullptr) {
              cur[si] = alloc->Alloc();
              cnt[si] = 0;
            }
            cur[si][cnt[si]++] = ptr[k];
            if (cnt[si] == ept) {  // private buffer full -> emit
              emit_chunk(j, cur[si], ept);
              cur[si] = nullptr;
              cnt[si] = 0;
            }
          }
          alloc->Free(ptr);
        }
      },
      /*granularity=*/1);

  // Consolidate the per-worker partial tails (up to W per bucket) into densely
  // packed chunks so each bucket stays dense-except-last: emit full chunks as
  // an accumulator fills and exactly one final partial.  Runs after the
  // parallel phase, so these emits get the highest (last) indices; total tail
  // data is < W*num_buckets*CHUNK_SIZE, negligible next to the streamed input.
  for (size_t b = 0; b < num_buckets; b++) {
    T* acc = nullptr;
    size_t acc_cnt = 0;
    for (size_t w = 0; w < W; w++) {
      const size_t si = w * num_buckets + b;
      T* src = cur[si];
      const size_t sc = cnt[si];
      if (src == nullptr) continue;
      size_t off = 0;
      while (off < sc) {
        if (acc == nullptr) {
          acc = alloc->Alloc();
          acc_cnt = 0;
        }
        const size_t take = std::min(ept - acc_cnt, sc - off);
        memcpy(acc + acc_cnt, src + off, take * sizeof(T));
        acc_cnt += take;
        off += take;
        if (acc_cnt == ept) {
          emit_chunk(b, acc, ept);
          acc = nullptr;
          acc_cnt = 0;
        }
      }
      alloc->Free(src);
    }
    if (acc_cnt > 0)
      emit_chunk(b, acc, acc_cnt);
    else if (acc)
      alloc->Free(acc);
  }

  writer.Wait();
  return out;
}

}  // namespace plaid

// ============================================================================
// flatten
// ============================================================================

namespace plaid {

inline chunk_seq flatten(const std::vector<chunk_seq>& chunk_sequences) {
  size_t count = 0;
  for (size_t i = 0; i < chunk_sequences.size(); i++) {
    count += chunk_sequences[i].chunks.size();
  }
  chunk_seq chunker;
  chunker.chunks.resize(count);
  size_t overall_counter = 0;
  for (size_t i = 0; i < chunk_sequences.size(); i++) {
    for (size_t k = 0; k < chunk_sequences[i].chunks.size(); k++) {
      auto c = chunk_sequences[i].chunks[k];
      c.index = overall_counter;
      chunker.chunks[overall_counter] = c;
      overall_counter++;
    }
  }
  return chunker;
}
inline chunk_seq flatten(const parlay::sequence<chunk_seq>& chunk_sequences) {
  size_t count = 0;
  for (size_t i = 0; i < chunk_sequences.size(); i++) {
    count += chunk_sequences[i].chunks.size();
  }
  chunk_seq chunker;
  chunker.chunks.resize(count);
  size_t overall_counter = 0;
  for (size_t i = 0; i < chunk_sequences.size(); i++) {
    for (size_t k = 0; k < chunk_sequences[i].chunks.size(); k++) {
      auto c = chunk_sequences[i].chunks[k];
      c.index = overall_counter;
      chunker.chunks[overall_counter] = c;
      overall_counter++;
    }
  }
  return chunker;
}

}  // namespace plaid

// ============================================================================
// materialize -- read a sequence into DRAM
// ============================================================================

namespace plaid {

// Read an entire out-of-core chunk_seq into a single in-DRAM parlay::sequence,
// preserving logical (index) order.  The caller is responsible for ensuring the
// whole sequence fits in DRAM -- materialize is the base case of algorithms
// like kth_smallest, which only call it once the residual set is small.
template <typename T>
parlay::sequence<T> materialize(const chunk_seq& seq,
                                size_t reader_threads = 10) {
  const size_t n_chunks = seq.chunks.size();

  // Per-chunk element offsets in index order (chunk.used is a byte count).
  // elem_offset[i] = number of elements in chunks[0 .. i-1].
  std::vector<size_t> elem_offset(n_chunks + 1, 0);
  for (size_t i = 0; i < n_chunks; i++)
    elem_offset[i + 1] = elem_offset[i] + seq.chunks[i].used / sizeof(T);
  const size_t n = elem_offset[n_chunks];

  parlay::sequence<T> out(n);

  // Workers poll chunks in arbitrary completion order; each scatters its chunk
  // into out[] at the offset dictated by the chunk's index, so the result is
  // ordered regardless of I/O completion order (the same scatter-by-index
  // pattern scan's pass 1 uses).  There is no accumulator to combine, so
  // the per-worker return value is an unused placeholder.
  RemoveWorker<T>(seq, /*reader_threads=*/std::max<size_t>(1, reader_threads),
                  [&](ChunkSequenceReader<T>& reader) {
                    while (true) {
                      auto [ptr, cnt, chunk_idx] = reader.Poll();
                      if (ptr == nullptr) break;
                      std::memcpy(out.data() + elem_offset[chunk_idx], ptr,
                                  cnt * sizeof(T));
                      reader.allocator.Free(ptr);
                    }
                    return 0;
                  });

  return out;
}

// Sequential materialize: same result as materialize(seq), read with blocking
// O_DIRECT preads on the calling thread instead of a ChunkSequenceReader.
//
// For use *inside* a parlay::parallel_for whose iterations each materialize one
// DRAM-sized piece (the per-bucket base case of random_shuffle / sample_sort).
// The eager materialize would there spin up a reader -- reader_threads io_uring
// rings and a nested parlay parallel region -- per call, so B concurrent calls
// mean B * reader_threads rings (the RLIMIT_MEMLOCK churn) and a per-call setup
// cost that a ~128 MB bucket never amortizes.  The outer loop already supplies
// the parallelism, so each bucket is cheapest read straight through.
template <typename T>
parlay::sequence<T> sequential_materialize(const chunk_seq& seq) {
  const size_t n_chunks = seq.chunks.size();
  if (n_chunks == 0) return {};

  // Read in logical (index) order regardless of vector order, so the result is
  // ordered even if the caller handed us headers that are not index-sorted.
  std::vector<const chunk*> ordered;
  ordered.reserve(n_chunks);
  for (const chunk& c : seq.chunks) ordered.push_back(&c);
  std::sort(ordered.begin(), ordered.end(),
            [](const chunk* a, const chunk* b) { return a->index < b->index; });

  std::vector<size_t> elem_offset(n_chunks + 1, 0);
  for (size_t i = 0; i < n_chunks; i++)
    elem_offset[i + 1] = elem_offset[i] + ordered[i]->used / sizeof(T);

  parlay::sequence<T> out(elem_offset[n_chunks]);

  // One bounce buffer for the whole pass: out.data() is not O_DIRECT-aligned,
  // and the read length must be rounded up past `used`, so each chunk lands in
  // the aligned buffer and is copied to its slice of the result.
  T* buf = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
  CHECK(buf != nullptr) << "sequential_materialize: buffer allocation failed";

  // The chunks of one bucket usually share a handful of drive files; cache the
  // fds so a bucket costs a few opens rather than one per chunk.
  std::map<std::string, int> fd_cache;
  for (size_t i = 0; i < n_chunks; i++) {
    const chunk* c = ordered[i];
    if (c->used == 0) continue;
    auto [it, inserted] = fd_cache.emplace(c->filename, -1);
    if (inserted) {
      it->second = open(c->filename.c_str(), O_RDONLY | O_DIRECT);
      SYSCALL(it->second);
    }
    SYSCALL(pread(it->second, buf, AlignUp(c->used), (off_t)c->begin_addr));
    std::memcpy(out.data() + elem_offset[i], buf, c->used);
  }

  for (auto& [name, fd] : fd_cache) close(fd);
  free(buf);
  return out;
}

// Delayed-source materialize: read a *fused* sequence straight into DRAM
// without forcing it to disk first.  d::force(chain) + materialize(seq) would
// move the intermediate out and back (n writes + n reads); this runs the chain
// during the one streaming read pass of its sources and lands the elements
// directly in the result, so the only I/O is the sources' reads.
//
// Most nodes size logical chunk i at ELEMS_PER_CHUNK (uint64_t-based), but that
// is a per-node convention, not a universal one -- e.g. cut_source<T> grids on
// CHUNK_SIZE/sizeof(T) so a re-windowed slice of a non-8-byte element type (a
// weighted_edge cut, say) still spans physical reads correctly.  So the offset
// of chunk ci in `out` is computed from a prefix sum of chunk_len(), not
// assumed to be ci * ELEMS_PER_CHUNK -- that assumption previously overflowed
// `out` (and its neighbors) for any node whose grid disagreed with it.
//
// SFINAE'd on D::value_type (which chunk_seq does not have) so a chunk_seq
// still selects the eager overload above.  Unlike force/filter there is no <=8B
// element limit: nothing goes to the on-disk chunk grid, so zip's std::pair
// elements can be materialized as-is.
template <class D, class = typename D::value_type>
parlay::sequence<typename D::value_type> materialize(const D& d) {
  using R = typename D::value_type;
  const size_t nc = d.num_chunks();
  std::vector<size_t> offset(nc + 1, 0);
  for (size_t i = 0; i < nc; i++) offset[i + 1] = offset[i] + d.chunk_len(i);

  parlay::sequence<R> out(offset[nc]);
  delayed::for_each_chunk(d, [&](size_t ci, size_t n, auto it) {
    R* dst = out.data() + offset[ci];
    for (size_t k = 0; k < n; k++) {
      dst[k] = *it;
      ++it;
    }
  });
  return out;
}

// Sequential delayed-source materialize: same result as materialize(d), but
// driven by delayed::sequential_for_each_chunk (blocking, calling-thread
// O_DIRECT preads) instead of delayed::for_each_chunk (its own
// ChunkSequenceReader + dispatcher thread).  Use this, not materialize(d),
// from *inside* an already-parallel outer loop over many small delayed
// ranges -- e.g. Bellman-Ford's per-vertex delayed::cut of its edge
// chunk_seq -- for the same reason sequential_materialize(chunk_seq) above
// exists.
template <class D, class = typename D::value_type>
parlay::sequence<typename D::value_type> sequential_materialize(const D& d) {
  delayed::SequentialReadContext ctx;
  return sequential_materialize(d, ctx);
}

// Context overload: reuses a caller-supplied SequentialReadContext (fd cache +
// buffer pool) across many calls instead of opening/allocating fresh state
// every time.  For a caller like Bellman-Ford that does one small
// delayed::cut materialize per vertex per round from inside an already
// parallel outer loop, one context per parlay::worker_id() (see
// chunk_bellman_ford.h) amortizes the opens/allocations across the whole
// algorithm instead of paying them O(rounds*n) times.
template <class D, class = typename D::value_type>
parlay::sequence<typename D::value_type> sequential_materialize(
    const D& d, delayed::SequentialReadContext& ctx) {
  using R = typename D::value_type;
  const size_t nc = d.num_chunks();
  std::vector<size_t> offset(nc + 1, 0);
  for (size_t i = 0; i < nc; i++) offset[i + 1] = offset[i] + d.chunk_len(i);

  parlay::sequence<R> out(offset[nc]);
  delayed::sequential_for_each_chunk(d, ctx, [&](size_t ci, size_t n, auto it) {
    R* dst = out.data() + offset[ci];
    for (size_t k = 0; k < n; k++) {
      dst[k] = *it;
      ++it;
    }
  });
  return out;
}

namespace delayed {

// Re-exposed under `delayed::` so callers that build a delayed chain (e.g.
// `delayed::cut`) can materialize it without stepping back out to the
// enclosing namespace.  Both overloads just forward to the definitions above:
// the existing generic materialize(D) already SFINAEs on D::value_type, so it
// accepts any fused delayed node (including cut_source) as-is; the chunk_seq
// overload exists only because a plain chunk_seq has no ::value_type and so
// can't reach that overload via qualified `delayed::materialize` lookup (which
// skips ADL into the enclosing namespace).
template <typename T>
parlay::sequence<T> materialize(const chunk_seq& seq,
                                size_t reader_threads = 10) {
  return plaid::materialize<T>(seq, reader_threads);
}

template <class D, class = typename D::value_type>
parlay::sequence<typename D::value_type> materialize(const D& d) {
  return plaid::materialize(d);
}

template <class D, class = typename D::value_type>
parlay::sequence<typename D::value_type> sequential_materialize(const D& d) {
  return plaid::sequential_materialize(d);
}

template <class D, class = typename D::value_type>
parlay::sequence<typename D::value_type> sequential_materialize(
    const D& d, SequentialReadContext& ctx) {
  return plaid::sequential_materialize(d, ctx);
}

}  // namespace delayed

}  // namespace plaid

// ============================================================================
// reverse
// ============================================================================

namespace plaid {

namespace detail {

// Reverses chunk c's first c.used/sizeof(T) elements in place, leaving any
// O_DIRECT-aligned padding past `used` untouched.
template <typename T>
void reverse_chunk_contents(const chunk& c) {
  const size_t n = c.used / sizeof(T);
  if (n < 2) return;
  T* buf = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
  CHECK(buf != nullptr) << "reverse: buffer allocation failed";
  int fd = open(c.filename.c_str(), O_RDWR | O_DIRECT);
  CHECK(fd >= 0) << "reverse: open failed for " << c.filename << ": "
                 << std::strerror(errno);
  SYSCALL(pread(fd, buf, CHUNK_SIZE, (off_t)c.begin_addr));
  for (size_t i = 0, j = n - 1; i < j; i++, j--) std::swap(buf[i], buf[j]);
  SYSCALL(pwrite(fd, buf, CHUNK_SIZE, (off_t)c.begin_addr));
  close(fd);
  free(buf);
}

}  // namespace detail

// Reverses a chunk_seq in place: the whole element sequence, read in index
// order, comes out exactly reversed. Implemented as two steps -- reverse each
// chunk's own payload, then reverse chunk order -- rather than a global
// element shuffle, so the pass is one read + one write per chunk and no
// element crosses a chunk boundary.
//
// NOTE: does NOT preserve the "dense-except-last" chunk_seq invariant. If the
// input's last chunk is partially used (the common case whenever n isn't a
// multiple of ELEMS_PER_CHUNK), that partial chunk becomes the *first* chunk
// after reversal, not the last -- std::reverse on the chunk headers moves it
// there, and per-chunk reversal alone can't relocate it back without an extra
// data-moving pass. The result is still exactly correct when read back via
// materialize()/to_vector() (both size a chunk_seq by summing each chunk's
// own `used` field), but must NOT be fed into primitives that instead assume
// only the *last* chunk can be partial -- notably plaid::size<T>(), the
// delayed layer's zip/chunk grid, and any DensePack-based primitive.
template <typename T>
chunk_seq& reverse(chunk_seq& seq) {
  parlay::parallel_for(0, seq.chunks.size(), [&](size_t i) {
    detail::reverse_chunk_contents<T>(seq.chunks[i]);
  });
  std::reverse(seq.chunks.begin(), seq.chunks.end());
  for (size_t i = 0; i < seq.chunks.size(); i++) seq.chunks[i].index = i;
  return seq;
}

}  // namespace plaid

#endif  // PLAID_PRIMITIVES_H
