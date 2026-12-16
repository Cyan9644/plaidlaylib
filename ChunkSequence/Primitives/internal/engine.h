// engine.h -- the streaming passes the eager primitives are built from.
// Include this to write a new primitive; using the existing ones does not
// require it.
//
//   ExternalTransform   read a chunk -> compute -> write one or more chunks
//                       (map, the second pass of scan)
//   RemoveWorker        read chunks, fold each worker's share into a local
//                       value, write nothing (reduce, find_if, histogram)
//   DensePack           pack variable-length results into full chunks, from
//                       generated input (flat_tabulate, pack)
//   DensePackStream     the same from a stored sequence, overlapping I/O with
//                       compute (filter, flat_map)

#ifndef PLAID_INTERNAL_ENGINE_H
#define PLAID_INTERNAL_ENGINE_H

#include <fcntl.h>
#include <parlay/parallel.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "ChunkSequence/Primitives/internal/reader.h"
#include "ChunkSequence/Primitives/internal/writer.h"
#include "absl/log/check.h"
#include "configs.h"
#include "parlay/primitives.h"
#include "parlay/sequence.h"
#include "utils/file_utils.h"

namespace plaid {

// Early in development we kept repeating the same logic for streaming passes
// like filter and scan.  These building blocks factor it out: a primitive
// specifies only what to do with one chunk, and the reader and writer are
// handled here.

// Hands out output blocks and sends them to the writer, recording a chunk
// descriptor for each.
template <typename R>
class ChunkEmitter {
 public:
  ChunkEmitter(const std::vector<std::string>& filenames,
               std::vector<std::atomic<size_t>>& file_offsets,
               std::atomic<size_t>& out_count, std::vector<chunk>& out_chunks,
               UnorderedFileWriter<R>& writer, size_t num_drives)
      : filenames_(filenames),
        file_offsets_(file_offsets),
        out_count_(out_count),
        out_chunks_(out_chunks),
        writer_(writer),
        num_drives_(num_drives) {
    static_assert(CHUNK_SIZE % sizeof(R) == 0,
                  "sizeof(R) must divide CHUNK_SIZE for O_DIRECT alignment");
  }

  // Number of R elements that fit in one output block.
  size_t out_cap() const { return CHUNK_SIZE / sizeof(R); }

  // Allocate a fresh, O_DIRECT-aligned CHUNK_SIZE output block.
  R* alloc() const {
    R* p = (R*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
    CHECK(p != nullptr) << "ChunkEmitter: allocation failed";
    return p;
  }
  /*
    Emit one output block holding `count` valid R elements.  The caller must
   have zero-padded the tail out to CHUNK_SIZE. ExternalTransform sorts by it
   and (when compacting) renumbers to a dense 0..k-1 to restore the
   index-ordered invariant.
   */
  void emit(std::shared_ptr<R> buf, size_t count, size_t logical_index) const {
    const size_t slot = out_count_.fetch_add(1);
    const size_t d = parlay::hash64(slot) % num_drives_;
    const size_t base = file_offsets_[d].fetch_add(CHUNK_SIZE);
    out_chunks_[slot] =
        chunk{filenames_[d], base, count * sizeof(R), logical_index};
    writer_.Push(std::move(buf), CHUNK_SIZE / sizeof(R), d, base);
  }

  void emit(R* buf, size_t count, size_t logical_index) const {
    emit(std::shared_ptr<R>(buf, free), count, logical_index);
  }

 private:
  const std::vector<std::string>& filenames_;
  std::vector<std::atomic<size_t>>& file_offsets_;
  std::atomic<size_t>& out_count_;
  std::vector<chunk>& out_chunks_;
  UnorderedFileWriter<R>& writer_;
  size_t num_drives_;
};

size_t get_used_bytes(const chunk_seq& seq) {
  size_t n = 0;
  for (size_t j = 0; j < seq.chunks.size(); j++) {
    n += seq.chunks[j].used;
  }
  return n;
}

// Read every chunk of seq, call body(in, n, index, emit) on each in parallel,
// and write whatever it emits.  A body copies what it needs out of `in`, which
// is recycled when it returns.
//
// @param max_out_per_input  Upper bound on emits per input chunk.
// @param compact            Renumber output chunks to a dense 0..k-1.
template <typename T, typename R = T, typename Body>
chunk_seq ExternalTransform(const chunk_seq& seq,
                            const std::string& result_prefix, Body body,
                            size_t max_out_per_input = 1, bool compact = true) {
  const size_t num_drives = GetSSDList().size();

  // Create/truncate one output file per drive.  The writer opens files with
  // O_CREAT so stale data from a prior run is cleared here
  std::vector<std::string> filenames(num_drives);
  parlay::parallel_for(
      0, num_drives,
      [&](size_t d) {
        filenames[d] = GetFileName(result_prefix, d);
        int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        SYSCALL(fd);
        SYSCALL(close(fd));
      },
      /*granularity=*/1);

  ChunkSequenceReader<T> reader;
  reader.PrepChunks(seq);
  reader.Start(5, 32, 16);

  UnorderedWriterConfig wcfg;
  wcfg.num_threads = num_drives;
  wcfg.io_uring_size = 32;
  wcfg.queue_size = 64;
  wcfg.num_files = num_drives;
  UnorderedFileWriter<R> writer;
  writer.Start(filenames, wcfg);

  // Output descriptors are filled by the emitter at slot = fetch_add order.
  std::vector<chunk> out_chunks(seq.chunks.size() * max_out_per_input);
  std::atomic<size_t> out_count{0};
  std::vector<std::atomic<size_t>> file_offsets(num_drives);
  for (auto& a : file_offsets) a.store(0, std::memory_order_relaxed);

  ChunkEmitter<R> emit(filenames, file_offsets, out_count, out_chunks, writer,
                       num_drives);

  parlay::parallel_for(
      0, parlay::num_workers(),
      [&](size_t) {
        while (true) {
          auto [ptr, n, idx] = reader.Poll();
          if (ptr == nullptr) break;
          body((const T*)ptr, n, idx, emit);
          reader.allocator.Free(ptr);
        }
      },
      /*granularity=*/1);

  writer.Wait();

  // The reader delivers chunks out of order, so restore global order by the
  // logical index the body assigned, then densify if requested.
  out_chunks.resize(out_count.load());
  std::sort(out_chunks.begin(), out_chunks.end(),
            [](const chunk& a, const chunk& b) { return a.index < b.index; });
  if (compact)
    for (size_t k = 0; k < out_chunks.size(); k++) out_chunks[k].index = k;

  return {out_chunks};
}

// Run worker(reader) once per parlay worker, all polling one shared reader
// until it is empty, and return each worker's result for the caller to combine.
template <typename T, typename WorkerFn>
auto RemoveWorker(const chunk_seq& seq, size_t reader_threads, WorkerFn worker)
    -> parlay::sequence<
        std::invoke_result_t<WorkerFn, ChunkSequenceReader<T>&>> {
  ChunkSequenceReader<T> reader;
  reader.PrepChunks(seq);
  // More IO threads than default keep the SSDs saturated; CPU is not the limit.
  reader.Start(reader_threads, 32, 8);
  return parlay::tabulate(
      parlay::num_workers(), [&](size_t) { return worker(reader); },
      /*granularity=*/1);
}

}  // namespace plaid

// ============================================================================
// Dense packing -- DensePack / DensePackStream
// ============================================================================

namespace plaid {

// Virtual chunks processed per batch.  Each batch holds at most
// DENSE_PACK_BATCH_SIZE * CHUNK_SIZE bytes of producer output in memory
// simultaneously (512 MB at the default of 128).
static constexpr size_t DENSE_PACK_BATCH_SIZE = 128;

// One virtual chunk's contribution: `count` R elements at `data`, in logical
// order.  The storage is owned by the producer's Batch (see DensePack).
template <typename R>
struct DensePackRun {
  const R* data;
  size_t count;
};

// Filtering or flat-tabulating leaves chunks partly empty, and writing them
// like that wastes space and I/O.  DensePack combines the survivors of
// neighboring chunks into full ones.
//
// produce(base, batch_n) computes virtual chunks [base, base+batch_n) and
// returns a batch whose run(b) gives the b-th chunk's survivors.
template <typename R, typename ProduceBatch>
chunk_seq DensePack(size_t num_virtual, const std::string& result_prefix,
                    ProduceBatch produce) {
  if (num_virtual == 0) return {};

  const size_t epct = CHUNK_SIZE / sizeof(R);  // elements per output chunk
  const size_t num_drives = GetSSDList().size();

  // Create/truncate one output file per drive so prior-run data is cleared
  std::vector<std::string> filenames(num_drives);
  parlay::parallel_for(
      0, num_drives,
      [&](size_t d) {
        filenames[d] = GetFileName(result_prefix, d);
        int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        SYSCALL(fd);
        SYSCALL(close(fd));
      },
      /*granularity=*/1);

  // Per-drive slot counter: next free CHUNK_SIZE-aligned slot in each file.
  std::vector<size_t> next_slot(num_drives, 0);
  std::mt19937_64 rng(std::random_device{}());
  std::uniform_int_distribution<size_t> drive_dist(0, num_drives - 1);

  // Carry: survivors from the current batch that don't yet fill a full output
  // chunk.  Invariant: carry.size() < epct at all times between batches.
  std::vector<R> carry;
  carry.reserve(epct);

  std::vector<chunk> out_chunks;
  size_t out_idx = 0;

  UnorderedWriterConfig wcfg;
  wcfg.num_threads = num_drives;
  wcfg.io_uring_size = 32;
  wcfg.queue_size = 64;
  wcfg.num_files = num_drives;
  UnorderedFileWriter<R> writer;
  writer.Start(filenames, wcfg);

  for (size_t base = 0; base < num_virtual; base += DENSE_PACK_BATCH_SIZE) {
    const size_t batch_n = std::min(DENSE_PACK_BATCH_SIZE, num_virtual - base);

    // 1. Produce this batch's runs (index order).  `batch` owns their
    //    storage until it is destroyed at the end of this iteration.
    auto batch = produce(base, batch_n);

    // 2. Prefix sums: offset[b] is the absolute position in the virtual
    //    output stream of run b's first element; the carry occupies
    //    [0, carry.size()).
    std::vector<size_t> offset(batch_n + 1);
    offset[0] = carry.size();
    for (size_t b = 0; b < batch_n; b++)
      offset[b + 1] = offset[b] + batch.run(b).count;

    const size_t total = offset[batch_n];
    const size_t num_out = total / epct;
    const size_t new_carry_cnt = total % epct;

    // 3. Allocate output buffers: num_out full chunks + 1 overflow for carry.
    const size_t packed_bytes = epct * sizeof(R);
    const size_t num_alloc = num_out + (new_carry_cnt > 0 ? 1 : 0);
    std::vector<R*> obuf(num_alloc, nullptr);
    for (size_t k = 0; k < num_alloc; k++) {
      obuf[k] = (R*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
      CHECK(obuf[k] != nullptr) << "DensePack: buffer allocation failed";
      if (packed_bytes < CHUNK_SIZE)
        memset((char*)obuf[k] + packed_bytes, 0, CHUNK_SIZE - packed_bytes);
    }
    if (!carry.empty() && num_alloc > 0)
      memcpy(obuf[0], carry.data(), carry.size() * sizeof(R));

    // 4. Parallel scatter, non-overlapping by prefix sums
    parlay::parallel_for(
        0, batch_n,
        [&](size_t b) {
          const DensePackRun<R> r = batch.run(b);
          if (r.count == 0) return;
          const R* src = r.data;
          size_t pos = offset[b], rem = r.count, src_o = 0;
          while (rem > 0) {
            const size_t k = pos / epct;
            const size_t off = pos % epct;
            const size_t can = std::min(rem, epct - off);
            memcpy(obuf[k] + off, src + src_o, can * sizeof(R));
            pos += can;
            src_o += can;
            rem -= can;
          }
        },
        /*granularity=*/1);

    // 5. Push full output chunks
    for (size_t k = 0; k < num_out; k++) {
      const size_t d = drive_dist(rng);
      const size_t slot = next_slot[d]++;
      writer.Push(std::shared_ptr<R>(obuf[k], free), CHUNK_SIZE / sizeof(R), d,
                  slot * CHUNK_SIZE);
      out_chunks.push_back(
          {filenames[d], slot * CHUNK_SIZE, CHUNK_SIZE, out_idx++});
    }

    // 6. Update the carry from the overflow buffer or clear it.
    carry.resize(new_carry_cnt);
    if (new_carry_cnt > 0) {
      memcpy(carry.data(), obuf[num_out], new_carry_cnt * sizeof(R));
      free(obuf[num_out]);
    }
  }

  // Flush the final partial chunk
  if (!carry.empty()) {
    R* buf = (R*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
    CHECK(buf != nullptr) << "DensePack: final chunk allocation failed";
    memset(buf, 0, CHUNK_SIZE);
    memcpy(buf, carry.data(), carry.size() * sizeof(R));
    const size_t d = drive_dist(rng);
    const size_t slot = next_slot[d]++;
    writer.Push(std::shared_ptr<R>(buf, free), CHUNK_SIZE / sizeof(R), d,
                slot * CHUNK_SIZE);
    out_chunks.push_back(
        {filenames[d], slot * CHUNK_SIZE, carry.size() * sizeof(R), out_idx++});
  }

  writer.Wait();
  return {out_chunks};
}

// The same packing for a stored input.  One long-lived reader feeds it, so
// reading, computing and packing all overlap.
//
// @tparam T     Input element type (matches the chunk_seq).
// @tparam R     Output element type.
// @tparam Body  (data, n, global_start, halo, halo_n) -> parlay::sequence<R>,
//               where halo is the first `halo` elements of the next chunk.
template <typename T, typename R, typename Body>
chunk_seq DensePackStream(const chunk_seq& seq,
                          const std::string& result_prefix, size_t halo,
                          Body body) {
  const size_t n_in = seq.chunks.size();
  if (n_in == 0) return {};

  const size_t epct = CHUNK_SIZE / sizeof(R);  // output elements per chunk
  const size_t num_drives = GetSSDList().size();

  // Global element index of each input chunk's first element (for gpos).
  std::vector<uint64_t> pos_of(n_in + 1);
  pos_of[0] = 0;
  for (size_t i = 0; i < n_in; i++)
    pos_of[i + 1] = pos_of[i] + seq.chunks[i].used / sizeof(T);

  // Create/truncate one output file per drive (writer opens O_CREAT, not
  // O_TRUNC).
  std::vector<std::string> filenames(num_drives);
  parlay::parallel_for(
      0, num_drives,
      [&](size_t d) {
        filenames[d] = GetFileName(result_prefix, d);
        int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        SYSCALL(fd);
        SYSCALL(close(fd));
      },
      /*granularity=*/1);

  UnorderedWriterConfig wcfg;
  wcfg.num_threads = num_drives;
  wcfg.io_uring_size = 32;
  wcfg.queue_size = 64;
  wcfg.num_files = num_drives;
  UnorderedFileWriter<R> writer;
  writer.Start(filenames, wcfg);

  // One persistent reader over the whole sequence.  Deeper than the old
  // per-window Start(5,32,16): 10 threads x 32 in-flight ≈ 320 outstanding
  // reads (~10/drive at 30 drives) keeps the drives fed.  Queue sizes bound
  // live input buffers; all three are tunable against the trace.
  ChunkSequenceReader<T> reader;
  reader.PrepChunks(seq);
  reader.Start(/*threads=*/10, /*queue_depth=*/32, /*max_requests=*/32,
               /*buf_queue_sz=*/128);

  // Per-chunk streaming state.
  std::vector<T*> inbuf(n_in, nullptr);  // dispatcher-set input buffers
  std::vector<parlay::sequence<R>> results(n_in);  // worker-set output runs
  std::unique_ptr<std::atomic<uint8_t>[]> computed(
      new std::atomic<uint8_t>[n_in]());
  std::unique_ptr<std::atomic<int>[]> in_rc(new std::atomic<int>[n_in]);
  for (size_t j = 0; j < n_in; j++)
    // Consumers of inbuf[j]: chunk j (own) + chunk j-1 (as its halo, if any).
    in_rc[j].store(1 + ((halo > 0 && j >= 1) ? 1 : 0),
                   std::memory_order_relaxed);

  auto drop_input = [&](size_t j) {
    if (in_rc[j].fetch_sub(1, std::memory_order_acq_rel) == 1)
      reader.allocator.Free(inbuf[j]);
  };

  SimpleQueue<size_t> ready;                  // compute-ready chunk ids
  ready.SetSizeLimit(DENSE_PACK_BATCH_SIZE);  // back-pressures the reader

  std::mutex pmtx;  // guards packer wait/notify
  std::condition_variable pcv;

  // Dispatcher: assemble out-of-order completions; release a chunk the moment
  // it (and, for halo>0, its right neighbor) has landed.  Single-threaded, so
  // present[]/pushed[] need no atomics; the ready queue gives workers the
  // happens-before on inbuf[].
  std::thread dispatcher([&] {
    std::vector<char> present(n_in, 0), pushed(n_in, 0);
    auto try_push = [&](size_t i) {
      if (pushed[i] || !present[i]) return;
      const bool halo_ready = (halo == 0) || (i + 1 == n_in) || present[i + 1];
      if (!halo_ready) return;
      pushed[i] = 1;
      ready.Push(i);
    };
    for (size_t done = 0; done < n_in; done++) {
      auto [buf, n, cidx] = reader.Poll();
      (void)n;
      CHECK(buf != nullptr) << "DensePackStream: short read";
      inbuf[cidx] = buf;
      present[cidx] = 1;
      try_push(cidx);                                 // cidx may now be ready
      if (halo > 0 && cidx >= 1) try_push(cidx - 1);  // cidx is (cidx-1)'s halo
    }
    ready.Close();
  });

  // Index-ordered packer: consume results[next] in order, threading the carry
  // through a single partially-filled output chunk `cur`.  Runs concurrently
  // with ongoing reads + compute of later chunks; packing is O(output) and
  // never the bottleneck, so the carry stays strictly sequential.
  std::vector<chunk> out_chunks;
  size_t out_idx = 0;
  std::vector<size_t> next_slot(num_drives, 0);
  std::mt19937_64 rng(std::random_device{}());
  std::uniform_int_distribution<size_t> drive_dist(0, num_drives - 1);

  std::thread packer([&] {
    // A full chunk is memcpy'd end-to-end before it is pushed, so we skip the
    // per-chunk zeroing and only zero-pad the tail bytes that actually reach
    // disk: the packed-elements tail on a full O_DIRECT write (a no-op when
    // sizeof(R) divides CHUNK_SIZE) and the trailing partial chunk's remainder.
    const size_t packed_bytes = epct * sizeof(R);
    R* cur = nullptr;
    size_t cur_n = 0;
    auto new_cur = [&] {
      cur = (R*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
      CHECK(cur != nullptr)
          << "DensePackStream: output buffer allocation failed";
      cur_n = 0;
    };
    new_cur();
    for (size_t next = 0; next < n_in; next++) {
      {
        std::unique_lock<std::mutex> lk(pmtx);
        pcv.wait(lk, [&] {
          return computed[next].load(std::memory_order_acquire) != 0;
        });
      }
      const R* src = results[next].data();
      size_t rem = results[next].size();
      while (rem > 0) {
        const size_t can = std::min(rem, epct - cur_n);
        memcpy(cur + cur_n, src, can * sizeof(R));
        cur_n += can;
        src += can;
        rem -= can;
        if (cur_n == epct) {  // full output chunk
          if (packed_bytes < CHUNK_SIZE)
            memset((char*)cur + packed_bytes, 0, CHUNK_SIZE - packed_bytes);
          const size_t d = drive_dist(rng);
          const size_t slot = next_slot[d]++;
          writer.Push(std::shared_ptr<R>(cur, free), epct, d,
                      slot * CHUNK_SIZE);
          out_chunks.push_back(
              {filenames[d], slot * CHUNK_SIZE, CHUNK_SIZE, out_idx++});
          new_cur();
        }
      }
      results[next] = parlay::sequence<R>();  // release run storage early
    }
    if (cur_n > 0) {  // final partial chunk
      memset((char*)cur + cur_n * sizeof(R), 0, CHUNK_SIZE - cur_n * sizeof(R));
      const size_t d = drive_dist(rng);
      const size_t slot = next_slot[d]++;
      writer.Push(std::shared_ptr<R>(cur, free), epct, d, slot * CHUNK_SIZE);
      out_chunks.push_back(
          {filenames[d], slot * CHUNK_SIZE, cur_n * sizeof(R), out_idx++});
    } else {
      free(cur);
    }
  });

  // Workers: build + compute each ready chunk, publish its run, release inputs.
  parlay::parallel_for(
      0, parlay::num_workers(),
      [&](size_t) {
        while (true) {
          auto [i, code] = ready.Poll((size_t)0);
          if (code == QueueCode::FINISH) break;
          const size_t n = seq.chunks[i].used / sizeof(T);
          const T* hbuf = nullptr;
          size_t hn = 0;
          if (halo > 0 && i + 1 < n_in) {
            hbuf = inbuf[i + 1];
            hn = std::min(halo, seq.chunks[i + 1].used / sizeof(T));
          }
          results[i] = body(inbuf[i], n, pos_of[i], hbuf, hn);
          computed[i].store(1, std::memory_order_release);
          {
            std::lock_guard<std::mutex> lk(pmtx);
          }  // pair with packer's wait
          pcv.notify_one();
          drop_input(i);                                    // own input buffer
          if (halo > 0 && i + 1 < n_in) drop_input(i + 1);  // halo buffer
        }
      },
      /*granularity=*/1);

  dispatcher.join();
  packer.join();
  writer.Wait();
  return {out_chunks};
}

}  // namespace plaid

#endif  // PLAID_INTERNAL_ENGINE_H
