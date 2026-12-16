// segmented_reduce.h -- the special primitive Bellman-Ford needs.
//
// Parlay writes a round of Bellman-Ford as a nested map/reduce: for every
// vertex, reduce over its in-edges.  Out of core, that is one small read per
// vertex.  segmented_reduce does the whole round as one streaming pass over the
// edge list, producing one reduced value per vertex.
//
// It lives here rather than with the general primitives because it has no
// parlay counterpart and only the graph code uses it:
//
//   PersistentChunkSequenceReader   a reader that keeps its threads and rings
//                                   alive between passes over the same chunks
//   PersistentReadContext           the same for a delayed sequence, so an
//                                   iterative algorithm pays setup once
//   segmented_reduce                one value per contiguous segment

#ifndef PLAID_SEGMENTED_REDUCE_H
#define PLAID_SEGMENTED_REDUCE_H

#include <liburing.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/delayed.h"
#include "ChunkSequence/Primitives/internal/reader.h"
#include "absl/log/check.h"
#include "parlay/primitives.h"
#include "parlay/sequence.h"

// this is a reader specific to fixed-iteration-point callers that re-read the
// same chunks many times, e.g. bellman-ford. the main difference is that it
// doesn't deallocate it worker threads, fds, etc. after a round because they
// can be reused on the next iteration. StartRound() should not be called again
// until Poll() has processed all reads from the prior round it is mostly a copy
// of the ChunkSequnceReader
template <typename T>
class PersistentChunkSequenceReader {
 public:
  using BufferData = typename ChunkSequenceReader<T>::BufferData;

  typename ChunkSequenceReader<T>::Allocator allocator;

  PersistentChunkSequenceReader() = default;
  PersistentChunkSequenceReader(const PersistentChunkSequenceReader&) = delete;
  PersistentChunkSequenceReader& operator=(
      const PersistentChunkSequenceReader&) = delete;

  ~PersistentChunkSequenceReader() { Shutdown(); }

  void Start(const chunk_seq& seq, size_t num_threads = 10,
             size_t queue_depth = 32, size_t max_requests = 16,
             size_t buf_queue_sz = 128) {
    CHECK(num_threads > 0);
    buffer_queue.SetSizeLimit(buf_queue_sz);
    total_reads = seq.chunks.size();

    for (const chunk& c : seq.chunks) {
      if (shared_fds.find(c.filename) == shared_fds.end()) {
        int fd = open(c.filename.c_str(), O_DIRECT | O_RDONLY);
        SYSCALL(fd);
        shared_fds[c.filename] = fd;
      }
    }

    for (size_t t = 0; t < num_threads; t++) {
      std::vector<chunk> work;
      for (size_t i = t; i < seq.chunks.size(); i += num_threads)
        work.push_back(seq.chunks[i]);
      worker_threads.push_back(std::make_unique<std::thread>(
          Worker, this, std::move(work), queue_depth, max_requests));
    }
  }

  // Total reads issued by one full round (sum of every thread's fixed work
  // list); callers poll exactly this many BufferData per round.
  size_t TotalReads() const { return total_reads; }

  // Begin a new round
  void StartRound() {
    {
      std::lock_guard<std::mutex> l(mu);
      generation++;
    }
    cv.notify_all();
  }

  // Get the next completed chunk of the current round. Returns (nullptr, 0, 0)
  // once shut down.

  BufferData Poll() {
    static BufferData nil{nullptr, 0, 0};
    return buffer_queue.Poll(nil).first;
  }

  void Shutdown() {
    {
      std::lock_guard<std::mutex> l(mu);
      if (shutting_down) return;
      shutting_down = true;
    }
    cv.notify_all();
    for (auto& t : worker_threads)
      if (t->joinable()) t->join();
    for (auto& [name, fd] : shared_fds) close(fd);
    shared_fds.clear();
  }

 private:
  std::mutex mu;
  std::condition_variable cv;
  uint64_t generation = 0;
  bool shutting_down = false;

  std::vector<std::unique_ptr<std::thread>> worker_threads;

  SimpleQueue<BufferData> buffer_queue;

  std::map<std::string, int> shared_fds;
  size_t total_reads = 0;
  // Basically duplicates here
  struct ReadRequest {
    T* data;
    size_t chunk_index;
    size_t used_bytes;  // actual data bytes in this chunk (may be < CHUNK_SIZE)
  };

  static void Worker(PersistentChunkSequenceReader* self,
                     std::vector<chunk> work, size_t queue_depth,
                     size_t max_requests) {
    struct io_uring ring;
    SYSCALL(
        InitIoUringWithRetry(queue_depth, &ring, IORING_SETUP_SINGLE_ISSUER));

    auto get_fd = [&](const std::string& name) -> int {
      return self->shared_fds.at(name);
    };

    auto* pool = (ReadRequest*)malloc(max_requests * sizeof(ReadRequest));
    CHECK(pool != nullptr)
        << "PersistentChunkSequenceReader: allocation failed";

    uint64_t local_gen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> l(self->mu);
        self->cv.wait(l, [&] {
          return self->generation > local_gen || self->shutting_down;
        });
        if (self->shutting_down) break;
        local_gen = self->generation;
      }

      // One full pass over this thread's fixed work list -- same
      // submit/reap logic as ChunkSequenceReader::Worker, replayed
      // fresh every round against the same, already-open ring.
      std::vector<ReadRequest*> free_pool;
      free_pool.reserve(max_requests);
      for (size_t i = 0; i < max_requests; i++) free_pool.push_back(pool + i);

      std::deque<chunk> pending(work.begin(), work.end());
      size_t outstanding = 0;
      size_t completed = 0;
      const size_t total = work.size();

      while (completed < total) {
        // Non-blocking reap of completed reads.
        while (outstanding > 0) {
          struct io_uring_cqe* cqe;
          if (io_uring_peek_cqe(&ring, &cqe) != 0) break;
          SYSCALL(cqe->res);
          auto* req = (ReadRequest*)io_uring_cqe_get_data(cqe);
          self->buffer_queue.Push(
              {req->data, req->used_bytes / sizeof(T), req->chunk_index});
          free_pool.push_back(req);
          outstanding--;
          completed++;
          io_uring_cqe_seen(&ring, cqe);
        }

        bool submitted = false;
        while (!free_pool.empty() && !pending.empty() &&
               outstanding < max_requests) {
          struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
          if (sqe == nullptr) break;

          const chunk c = pending.front();
          pending.pop_front();

          auto* req = free_pool.back();
          free_pool.pop_back();
          req->data = self->allocator.Alloc();
          req->chunk_index = c.index;
          req->used_bytes = c.used;

          // O_DIRECT requires the read size to be page-aligned
          size_t read_size = AlignUp(c.used);
          io_uring_prep_read(sqe, get_fd(c.filename), req->data, read_size,
                             c.begin_addr);
          io_uring_sqe_set_data(sqe, req);
          outstanding++;
          submitted = true;
        }

        if (submitted) SYSCALL(io_uring_submit(&ring));

        // If the ring is full and there's nothing more to submit,
        // wait for at least one completion before looping.
        if (outstanding > 0 && (pending.empty() || free_pool.empty()) &&
            !submitted) {
          struct io_uring_cqe* cqe;
          SYSCALL(io_uring_wait_cqe(&ring, &cqe));
          SYSCALL(cqe->res);
          auto* req = (ReadRequest*)io_uring_cqe_get_data(cqe);
          self->buffer_queue.Push(
              {req->data, req->used_bytes / sizeof(T), req->chunk_index});
          free_pool.push_back(req);
          outstanding--;
          completed++;
          io_uring_cqe_seen(&ring, cqe);
        }
      }
    }

    io_uring_queue_exit(&ring);
    free(pool);
  }
};

namespace plaid {
namespace delayed {

// Reusable execution context for repeatedly running for_each_chunk /
// segmented_reduce over the SAME physical read plan across many calls -- the
// async-driver analogue of SequentialReadContext above, but for
// for_each_chunk's ChunkSequenceReader/dispatcher-thread path instead of
// sequential_for_each_chunk's blocking-pread path.
//
// Meant to be constructed ONCE outside a fixed-point iteration's round loop
// (e.g. external_bellman_ford_fast, ChunkSequence/examples/
// chunk_bellman_ford.h) and passed into every round's
// for_each_chunk/segmented_reduce call, so the expensive part -- io_uring
// rings, reader OS threads, and fd opens (see PersistentChunkSequenceReader,
// above) -- is paid ONCE for the whole run instead of once per
// round.
//
// CONTRACT (same-shape reads): every call sharing one PersistentReadContext<D>
// must plan to the exact same physical reads, in the same order, as the `d`
// passed to the constructor -- same source chunk_seq(s), same chunk
// count/order.  The context plans ONCE (at construction) and its
// PersistentChunkSequenceReader replays that fixed plan every round; only
// `d`'s runtime VALUES (e.g. a captured distance array) may differ between
// calls, not its STRUCTURE.  This holds for Bellman-Ford: `graph.edges` /
// `graph.degree_scan` never change across rounds, only the map lambda's
// captured `d` does, so per_edge's plan (chunks read from graph.edges) is
// identical every round.  A caller whose read plan genuinely differs between
// calls must NOT share a context -- use the plain (non-context) overloads.
// The context-aware for_each_chunk overload below CHECKs this contract on
// every call (fail loud rather than silently misroute completions).
//
// CONCURRENCY: at most one call into a shared context may be in flight at a
// time (mirrors PersistentChunkSequenceReader's single-round-in-flight
// requirement).  A fixed-point round loop is inherently sequential -- each
// round's call fully returns before the next round starts -- so this holds
// trivially and needs no extra synchronization on the caller side.
//
// LIFETIME: must outlive every for_each_chunk/segmented_reduce call that uses
// it.  Non-copyable (owns threads/fds via its reader).
template <class D>
class PersistentReadContext {
 public:
  explicit PersistentReadContext(const D& d, size_t reader_threads = 10,
                                 size_t queue_depth = 32,
                                 size_t max_requests = 16,
                                 size_t buf_queue_sz = 128) {
    const size_t nc = d.num_chunks();
    auto pc = detail::plan_chunks(d, nc);
    expected_reads = std::move(pc.refs);
    chunk_seq rs;
    rs.chunks = expected_reads;
    if (!expected_reads.empty())
      reader.Start(rs, reader_threads, queue_depth, max_requests, buf_queue_sz);
  }

  PersistentReadContext(const PersistentReadContext&) = delete;
  PersistentReadContext& operator=(const PersistentReadContext&) = delete;
  ~PersistentReadContext() =
      default;  // reader's dtor joins threads, closes fds

  PersistentChunkSequenceReader<char> reader;
  std::vector<chunk>
      expected_reads;  // captured at construction; validated every call
};

// Persistent-context overload: reuses ctx's already-running io_uring rings +
// reader worker threads (see PersistentReadContext /
// PersistentChunkSequenceReader) instead of building a fresh
// ChunkSequenceReader/reader-thread set for this call.  `d` must plan to the
// SAME physical reads every call sharing `ctx` (see PersistentReadContext's
// class doc above) -- validated via CHECK below. The dispatcher thread and
// compute-worker pool are still spawned fresh each call (cheap: no io_uring/fd
// setup); only ctx's reader persists across calls. `compute_workers` has the
// same meaning as the plain overload.
template <class D, class Body>
void for_each_chunk(const D& d, Body&& body, PersistentReadContext<D>& ctx,
                    size_t compute_workers = 0) {
  const size_t nc = d.num_chunks();
  if (nc == 0) return;
  if (compute_workers == 0) compute_workers = parlay::num_workers();

  auto pc = detail::plan_chunks(d, nc);
  std::vector<chunk>& refs = pc.refs;
  std::vector<uint32_t>& owner = pc.owner;
  std::vector<size_t>& first = pc.first;
  std::vector<size_t>& remaining = pc.remaining;
  std::vector<std::vector<char*>>& cbufs = pc.cbufs;
  std::vector<std::vector<uint32_t>>& cslots = pc.cslots;
  const size_t total = refs.size();

  CHECK(total == ctx.expected_reads.size())
      << "PersistentReadContext: read plan changed between calls (expected "
      << ctx.expected_reads.size() << " reads, got " << total << ")";
  for (size_t k = 0; k < total; k++)
    CHECK(refs[k].filename == ctx.expected_reads[k].filename &&
          refs[k].begin_addr == ctx.expected_reads[k].begin_addr &&
          refs[k].used == ctx.expected_reads[k].used)
        << "PersistentReadContext: read plan diverged at read " << k
        << " -- shared contexts require an identical physical read plan "
           "on every call (see PersistentReadContext's class doc)";

  auto run_chunk = [&](size_t ci) {
    Resolver r{&cbufs[ci], &cslots[ci], 0};
    auto it = d.build(ci, r);
    body(ci, d.chunk_len(ci), it);
  };

  if (total == 0) {  // pure index: no I/O
    parlay::parallel_for(0, nc, [&](size_t ci) { run_chunk(ci); }, 1);
    return;
  }

  ctx.reader.StartRound();  // cheap: no ring/thread/fd churn

  SimpleQueue<size_t> ready;
  ready.SetSizeLimit(FILTER_BATCH_SIZE);

  std::thread dispatcher([&] {
    for (size_t ci = 0; ci < nc; ci++)
      if (remaining[ci] == 0) ready.Push(ci);
    for (size_t done = 0; done < total; done++) {
      auto [buf, n, rid] = ctx.reader.Poll();
      (void)n;
      CHECK(buf != nullptr) << "delayed: short read";
      const size_t ci = owner[rid];
      cbufs[ci][rid - first[ci]] = buf;
      if (--remaining[ci] == 0) ready.Push(ci);
    }
    ready.Close();
  });

  parlay::parallel_for(
      0, compute_workers,
      [&](size_t) {
        while (true) {
          auto [ci, code] = ready.Poll((size_t)0);
          if (code == QueueCode::FINISH) break;
          run_chunk(ci);
          for (char* p : cbufs[ci])
            if (p) ctx.reader.allocator.Free(p);
        }
      },
      1);

  dispatcher.join();
}

namespace detail {
// segmented_reduce's shared body: `bounds` (size num_segments+1, exclusive
// prefix over D's own element indices, bounds[0]==0, bounds.back()==d.length())
// partitions D into contiguous segments; returns one R per segment,
// monoid-reduced over every element in that segment.  One streaming pass
// regardless of how many segments there are or how many chunks a segment
// spans: each chunk classifies every segment it touches as fully owned (no
// other chunk can touch it -> written directly) or boundary (touches the
// chunk's first or last element -> stashed per chunk index for an
// O(n_chunks) sequential merge afterward, chaining through segments spanning
// many consecutive chunks).  D can be any delayed sequence, so a preceding
// map/zip/etc. fuses into this one pass instead of paying a separate read.
// `run_pass(body)` is either the plain-reader or the persistent-context
// for_each_chunk call -- factored out so both segmented_reduce overloads share
// this boundary-merge logic verbatim.
template <class D, class Monoid, class RunPass>
parlay::sequence<typename D::value_type> segmented_reduce_generic(
    const D& d, const parlay::sequence<size_t>& bounds, Monoid m,
    RunPass&& run_pass) {
  using R = typename D::value_type;
  const size_t nc = d.num_chunks();
  const size_t num_segments = bounds.size() - 1;

  std::vector<size_t> chunk_start(nc + 1,
                                  0);  // global element offset of chunk i
  for (size_t i = 0; i < nc; i++)
    chunk_start[i + 1] = chunk_start[i] + d.chunk_len(i);

  parlay::sequence<R> out(num_segments, m.identity);
  std::vector<std::vector<std::pair<size_t, R>>> boundary(nc);

  run_pass([&](size_t ci, size_t n, auto it) {
    if (n == 0) return;
    const size_t global_start = chunk_start[ci];
    const size_t global_end = global_start + n;

    const size_t v_lo =
        (size_t)(std::upper_bound(bounds.begin(), bounds.end(), global_start) -
                 bounds.begin()) -
        1;
    const size_t v_hi = (size_t)(std::upper_bound(bounds.begin(), bounds.end(),
                                                  global_end - 1) -
                                 bounds.begin()) -
                        1;

    auto finalize = [&](size_t v, R val) {
      const bool is_boundary = (v == v_lo && bounds[v_lo] < global_start) ||
                               (v == v_hi && bounds[v_hi + 1] > global_end);
      if (is_boundary)
        boundary[ci].push_back({v, val});
      else
        out[v] = val;
    };

    size_t cur_v = v_lo;
    R cur_val = m.identity;
    for (size_t i = 0; i < n; i++) {
      const size_t g = global_start + i;
      while (g >= bounds[cur_v + 1]) {
        finalize(cur_v, cur_val);
        cur_v++;
        cur_val = m.identity;
      }
      cur_val = m(cur_val, *it);
      ++it;
    }
    finalize(cur_v, cur_val);
  });

  bool have_open = false;
  size_t open_v = 0;
  R open_val = m.identity;
  for (size_t c = 0; c < nc; c++) {
    for (auto& [v, val] : boundary[c]) {
      if (have_open && v == open_v) {
        open_val = m(open_val, val);
      } else {
        if (have_open) out[open_v] = open_val;
        open_v = v;
        open_val = val;
        have_open = true;
      }
    }
  }
  if (have_open) out[open_v] = open_val;

  return out;
}
}  // namespace detail

template <class D, class Monoid>
parlay::sequence<typename D::value_type> segmented_reduce(
    const D& d, const parlay::sequence<size_t>& bounds, Monoid m,
    size_t reader_threads = 10) {
  return detail::segmented_reduce_generic(d, bounds, m, [&](auto&& body) {
    for_each_chunk(d, std::forward<decltype(body)>(body), reader_threads);
  });
}

// Persistent-context overload: see PersistentReadContext's class doc and the
// context-aware for_each_chunk overload above for the reuse mechanism and its
// same-read-plan contract.
template <class D, class Monoid>
parlay::sequence<typename D::value_type> segmented_reduce(
    const D& d, const parlay::sequence<size_t>& bounds, Monoid m,
    PersistentReadContext<D>& ctx) {
  return detail::segmented_reduce_generic(d, bounds, m, [&](auto&& body) {
    for_each_chunk(d, std::forward<decltype(body)>(body), ctx);
  });
}

}  // namespace delayed
}  // namespace plaid

#endif  // PLAID_SEGMENTED_REDUCE_H
