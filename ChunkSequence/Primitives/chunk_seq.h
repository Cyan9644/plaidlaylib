// chunk_seq.h -- the data model: an ordered sequence stored across many SSDs.
//
// A chunk_seq is a logical sequence split into CHUNK_SIZE chunks, each living
// at an O_DIRECT-aligned offset in a file on one of the drives.  Chunks are
// spread randomly (balls-in-bins) so a pass over the sequence keeps every
// drive busy.
//
// Invariants every primitive relies on and preserves:
//   * index-ordered:      chunks[i].index == i
//   * dense-except-last:  every chunk but the last is full (the exceptions
//                         say so in their own comments)
//
// To build one: tabulate, iota, to_chunk_seq (from DRAM), from_file.

#ifndef CHUNK_SEQ_H
#define CHUNK_SEQ_H

#include <fcntl.h>
#include <parlay/parallel.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/internal/writer.h"
#include "absl/log/check.h"
#include "configs.h"
#include "parlay/primitives.h"
#include "parlay/sequence.h"
#include "utils/file_utils.h"

constexpr size_t ELEMS_PER_CHUNK = CHUNK_SIZE / sizeof(uint64_t);

struct chunk {
  std::string filename;  // the file that this chunk lives in
  size_t begin_addr;     // where in the file we should begin the read
  size_t used;   // how much of the prefix consists of data for this chunk
  size_t index;  // index of this chunk in the chunk_seq
};

// The element type is not part of chunk_seq: methods and primitives take it as
// a template argument, defaulting to uint64_t.
struct chunk_seq {
  // this vector is ordered by index
  std::vector<chunk> chunks;

  // this is mostly internal but it's helpful to be able to reorder
  static void sort_by_indices(std::vector<const chunk*>& seq) {
    std::sort(seq.begin(), seq.end(), [](const chunk* a, const chunk* b) {
      return a->index < b->index;
    });
  }

  // consolidate is intended to read all chunks in their index order and write
  // them back to a single file. Chunks may be out of order in the sequence, so
  // the first thing to do is sort them by their logical index. Then, pread each
  // chunk and write to the desired file with buffered, unaligned I/O.

  void consolidate(const std::string& output_path) const {
    int out_fd = open(output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);

    CHECK(out_fd >= 0) << "consolidate: open(" << output_path
                       << ") failed: " << std::strerror(errno);

    // Reorder by logical order
    std::vector<const chunk*> ordered;
    ordered.reserve(chunks.size());
    for (const auto& c : chunks) ordered.push_back(&c);
    sort_by_indices(ordered);

    void* buf = aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
    CHECK(buf != nullptr) << "consolidate: buffer allocation failed";

    // We don't want to open fds for files that already have them, so we cache
    // the file descriptors and reuse them if the same reference is used again
    // this is extremely slow because it has no parallelism at all. I'm sure
    // this could be sped up so we'll put this on the bucket list for later.
    std::map<std::string, int> fd_cache;
    for (const chunk* c : ordered) {
      if (c->used == 0) continue;
      auto [it, inserted] = fd_cache.emplace(c->filename, -1);
      if (inserted) {
        it->second = open(c->filename.c_str(), O_DIRECT | O_RDONLY);
        CHECK(it->second >= 0) << "consolidate: open(" << c->filename
                               << ") failed: " << std::strerror(errno)
                               << "; soft RLIMIT_NOFILE=" << SoftFdLimit();
      }
      const ssize_t got =
          pread(it->second, buf, AlignUp(c->used), (off_t)c->begin_addr);
      CHECK(got >= (ssize_t)c->used)
          << "consolidate: pread(" << c->filename << ", chunk " << c->index
          << ") returned " << got << " of " << c->used
          << " bytes: " << std::strerror(errno);
      const ssize_t put = write(out_fd, buf, c->used);
      CHECK(put == (ssize_t)c->used)
          << "consolidate: write(" << output_path << ") returned " << put
          << " of " << c->used << " bytes: " << std::strerror(errno);
    }

    free(buf);
    for (auto& [name, fd] : fd_cache) close(fd);
    close(out_fd);
  }
  const size_t headers_size() { return this->chunks.size(); }

  // Not to be used for anything but testing, as you would never actually bring
  // an SSD sequence into DRAM
  template <typename T = uint64_t>
  std::vector<T> to_vector() const {
    // Process chunks in logical index order regardless of vector ordering
    // TODO: This is not necessary because we have the indexing invariant but
    // probably is fine anyways
    std::vector<const chunk*> ordered;
    ordered.reserve(chunks.size());
    for (const auto& c : chunks) ordered.push_back(&c);
    std::sort(
        ordered.begin(), ordered.end(),
        [](const chunk* a, const chunk* b) { return a->index < b->index; });

    // Prefix-sum element counts
    std::vector<size_t> offset(ordered.size() + 1, 0);
    for (size_t i = 0; i < ordered.size(); i++) {
      CHECK(ordered[i]->used % sizeof(T) == 0)
          << "to_vector: chunk byte size not a multiple of sizeof(T)";
      offset[i + 1] = offset[i] + ordered[i]->used / sizeof(T);
    }

    std::vector<T> out(offset.back());
    if (ordered.empty()) return out;

    // Open each distinct file once, read-only = fine to share
    std::map<std::string, int> fds;
    for (const chunk* c : ordered)
      if (c->used && fds.find(c->filename) == fds.end()) {
        int fd = open(c->filename.c_str(), O_DIRECT | O_RDONLY);
        SYSCALL(fd);
        fds[c->filename] = fd;
      }

    // One reusable aligned buffer per worker
    const size_t W = std::max<size_t>(1, parlay::num_workers());
    std::vector<T*> wbuf(W, nullptr);

    parlay::parallel_for(
        0, ordered.size(),
        [&](size_t i) {
          const chunk* c = ordered[i];
          if (c->used == 0) return;
          const size_t w = parlay::worker_id();
          if (wbuf[w] == nullptr) {
            wbuf[w] = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
            CHECK(wbuf[w] != nullptr) << "to_vector: buffer allocation failed";
          }
          SYSCALL(pread(fds.at(c->filename), wbuf[w], AlignUp(c->used),
                        (off_t)c->begin_addr));
          memcpy(out.data() + offset[i], wbuf[w], c->used);
        },
        /*granularity=*/1);

    for (T* b : wbuf)
      if (b) free(b);
    for (auto& [name, fd] : fds) close(fd);

    return out;
  }

  // In case you need to get a single value from the sequence, we support the []
  // operator.
  template <typename T = uint64_t>
  T operator[](size_t i) const {
    static_assert(CHUNK_SIZE % sizeof(T) == 0,
                  "sizeof(T) must divide CHUNK_SIZE");
    const size_t ept = CHUNK_SIZE / sizeof(T);
    const size_t ci = i / ept;
    const size_t off = (i % ept) * sizeof(T);  // byte offset within the chunk
    CHECK(ci < chunks.size()) << "operator[]: index " << i << " out of range";
    const chunk& c = chunks[ci];
    CHECK(off < c.used) << "operator[]: index " << i << " past end of chunk "
                        << ci;

    const size_t byte = c.begin_addr + off;
    const size_t block = AlignDown(byte);  // O_DIRECT-aligned start

    void* buf = aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, O_DIRECT_MULTIPLE);
    CHECK(buf != nullptr) << "operator[]: buffer allocation failed";
    int fd = open(c.filename.c_str(), O_DIRECT | O_RDONLY);
    SYSCALL(fd);
    SYSCALL(pread(fd, buf, O_DIRECT_MULTIPLE, (off_t)block));
    T value;
    memcpy(&value, (char*)buf + (byte - block), sizeof(T));
    close(fd);
    free(buf);
    return value;
  }

  // I don't think you'll really ever need to do this, but we also support
  // adding to a sequence. This is easy if there's an existing chunk that isn't
  // full, but the cost is roughly the same either way.
  template <typename T = uint64_t>
  void push_back(T value) {
    static_assert(CHUNK_SIZE % sizeof(T) == 0,
                  "sizeof(T) must divide CHUNK_SIZE");
    CHECK(!chunks.empty()) << "push_back: cannot push onto an empty chunk_seq";

    chunk& last = chunks.back();
    if (last.used < CHUNK_SIZE) {
      // the last chunk is not full, so we can directly write and modify it to
      // accomodate the new value
      const size_t byte = last.begin_addr + last.used;
      const size_t block = AlignDown(byte);

      void* buf = aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, O_DIRECT_MULTIPLE);
      CHECK(buf != nullptr) << "push_back: buffer allocation failed";
      int fd = open(last.filename.c_str(), O_DIRECT | O_RDWR);
      SYSCALL(fd);
      SYSCALL(pread(fd, buf, O_DIRECT_MULTIPLE, (off_t)block));
      memcpy((char*)buf + (byte - block), &value, sizeof(T));
      SYSCALL(pwrite(fd, buf, O_DIRECT_MULTIPLE, (off_t)block));
      close(fd);
      free(buf);
      last.used += sizeof(T);
      return;
    }
    // the last chunk is full, so we need to add a new one. We prefer this to be
    // the drive with the fewest current chunks, but notice that this could lead
    // to degraded performance if it devolves into round robin: user accesses
    // chunk 1, 4, 7, 10, etc.
    std::map<std::string, size_t> counts;
    for (const chunk& c : chunks) counts[c.filename]++;
    const std::string* target = nullptr;
    size_t best = SIZE_MAX;
    for (const auto& [name, cnt] : counts)
      if (cnt < best) {
        best = cnt;
        target = &name;
      }
    const std::string filename = *target;
    const size_t slot = best;
    const size_t begin_addr = slot * CHUNK_SIZE;

    // Grow the file to cover the new slot (matches tabulate's allocation).
    int fd = open(filename.c_str(), O_DIRECT | O_RDWR);
    SYSCALL(fd);
    const size_t file_size = (slot + 1) * CHUNK_SIZE;
    if (fallocate(fd, 0, 0, (off_t)file_size) != 0)
      SYSCALL(ftruncate(fd, (off_t)file_size));

    void* buf = aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, O_DIRECT_MULTIPLE);
    CHECK(buf != nullptr) << "push_back: buffer allocation failed";
    memset(buf, 0, O_DIRECT_MULTIPLE);
    memcpy(buf, &value, sizeof(T));
    SYSCALL(pwrite(fd, buf, O_DIRECT_MULTIPLE, (off_t)begin_addr));
    close(fd);
    free(buf);

    chunks.push_back({filename, begin_addr, sizeof(T), chunks.size()});
  }
};

namespace plaid {

/**
 * Build a chunk_seq by applying f to every index in [0, n).
 *
 * Output files are named result_prefix + drive_index on each SSD drive.
 * Each chunk holds a contiguous slice [start, start+count) of indices and is
 * randomly assigned to a drive for load balancing.  Within a drive file the
 * assigned chunks are packed at offsets 0, CHUNK_SIZE, 2*CHUNK_SIZE, …, so
 * every begin_addr is O_DIRECT-aligned.
 *
 * Writes go through UnorderedFileWriter (io_uring) into pre-fallocated files.
 * A queue of 64 in-flight buffers (256 MB) caps DRAM usage.
 */
template <typename T = uint64_t, typename F>
chunk_seq tabulate(size_t n, const std::string& result_prefix, F f,
                   size_t io_threads = 0) {
  static_assert(CHUNK_SIZE % sizeof(T) == 0,
                "sizeof(T) must divide CHUNK_SIZE for O_DIRECT alignment");
  const size_t ept = CHUNK_SIZE / sizeof(T);
  const size_t num_chunks = (n + ept - 1) / ept;
  const size_t num_drives = GetSSDList().size();

  // how many ring writer  threads shuld we get?
  //  at least 1 per drive in the case where there are no existing I/O threads,
  //  but if there are existing I/O threads, then that number if it's less than
  //  the # of drives.
  // this is to prevent the number of threads increasing rapidly in the case of
  // concurrent tabulates, e.g. for samplesort's base cases.
  const size_t wthreads =
      (io_threads == 0) ? num_drives
                        : std::max<size_t>(1, std::min(io_threads, num_drives));

  // Semi-random hashing for sequence distribution across SSDs
  std::vector<size_t> drive_of(num_chunks);
  {
    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, num_drives - 1);
    for (size_t i = 0; i < num_chunks; i++) drive_of[i] = dist(rng);
  }

  std::vector<std::vector<size_t>> drive_chunks(num_drives);
  for (size_t i = 0; i < num_chunks; i++)
    drive_chunks[drive_of[i]].push_back(i);

  std::vector<size_t> slot_of(num_chunks);
  for (size_t d = 0; d < num_drives; d++)
    for (size_t s = 0; s < drive_chunks[d].size(); s++)
      slot_of[drive_chunks[d][s]] = s;

  // Build filenames and pre-allocate each drive file to its final
  // size so io_uring can write to arbitrary slot offsets
  std::vector<std::string> filenames(num_drives);
  parlay::parallel_for(
      0, num_drives,
      [&](size_t d) {
        filenames[d] = GetFileName(result_prefix, d);
        const size_t file_size = drive_chunks[d].size() * CHUNK_SIZE;
        if (file_size == 0) return;
        int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        SYSCALL(fd);
        // fallocate guarantees contiguous allocation; fall back to ftruncate
        // on filesystems that don't support it (e.g. tmpfs).
        if (fallocate(fd, 0, 0, (off_t)file_size) != 0)
          SYSCALL(ftruncate(fd, (off_t)file_size));
        SYSCALL(close(fd));
      },
      1);

  // Build the output chunk descriptors (all metadata is known before any
  // data is written)
  std::vector<chunk> chunks(num_chunks);
  for (size_t i = 0; i < num_chunks; i++) {
    const size_t start = i * ept;
    const size_t count = std::min(ept, n - start);
    chunks[i] = {filenames[drive_of[i]], slot_of[i] * CHUNK_SIZE,
                 count * sizeof(T), i};
  }

  // One io_uring writer thread per drive; in-flight DRAM is limited by the
  // queue size to  64 * 4 MB = 256 MB at any one time
  UnorderedWriterConfig wcfg;
  wcfg.num_threads = wthreads;
  wcfg.io_uring_size = 32;
  wcfg.queue_size = 64;
  wcfg.num_files = num_drives;
  UnorderedFileWriter<T> writer;
  writer.Start(filenames, wcfg);

  // Stream chunks to the writer: a fixed pool of generator threads each walks
  // a strided slice of chunk indices, generating ONE chunk buffer at a time
  // and handing it off before producing the next.  Peak DRAM is therefore
  // bounded by (num_gen_threads + queue_size) * CHUNK_SIZE regardless of how
  // large n is — we never materialize all chunks at once.  SimpleQueue::Push
  // blocks when the writer queue is full, so generators throttle to write
  // throughput instead of racing ahead and exhausting memory.
  const size_t num_gen_threads =
      std::min((size_t)parlay::num_workers(), num_chunks);
  parlay::parallel_for(
      0, num_gen_threads,
      [&](size_t t) {
        for (size_t i = t; i < num_chunks; i += num_gen_threads) {
          const size_t start = i * ept;
          const size_t count = std::min(ept, n - start);

          T* buf = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
          CHECK(buf != nullptr) << "tabulate: buffer allocation failed";
          for (size_t j = 0; j < count; j++) buf[j] = f(start + j);
          if (count < ept) memset(buf + count, 0, (ept - count) * sizeof(T));

          // Hand ownership of this buffer to the writer (freed once its write
          // completes) and move on to the next chunk in this thread's slice.
          writer.Push(std::shared_ptr<T>(buf, free), CHUNK_SIZE / sizeof(T),
                      drive_of[i], slot_of[i] * CHUNK_SIZE);
        }
      },
      /*granularity=*/1);

  writer.Wait();
  return {chunks};
}

chunk_seq iota(size_t n) {
  return tabulate<uint64_t>(n, "iota", [](size_t i) { return (uint64_t)i; });
}

// Takes a local files and creates a distributed chunk_seq
// this method doesn't make a whole lot of sense practically unless files are
// striped or otherwise distributed across SSDs.
template <typename T = uint64_t>
chunk_seq from_file(const std::string& input_path,
                    const std::string& result_prefix = "chunkseq") {
  static_assert(CHUNK_SIZE % sizeof(T) == 0,
                "sizeof(T) must divide CHUNK_SIZE for O_DIRECT alignment");

  int in_fd = open(input_path.c_str(), O_RDONLY);
  SYSCALL(in_fd);
  struct stat st;
  SYSCALL(fstat(in_fd, &st));
  const size_t nbytes = (size_t)st.st_size;
  CHECK(nbytes % sizeof(T) == 0)
      << "from_file: file size " << nbytes << " not a multiple of sizeof(T)";
  const size_t n = nbytes / sizeof(T);

  const size_t ept = CHUNK_SIZE / sizeof(T);
  const size_t num_chunks = (n + ept - 1) / ept;
  if (num_chunks == 0) {
    close(in_fd);
    return {};
  }
  const size_t num_drives = GetSSDList().size();

  // Balls-in-bins drive assignment + per-drive slot index, exactly as tabulate.
  std::vector<size_t> drive_of(num_chunks);
  {
    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, num_drives - 1);
    for (size_t i = 0; i < num_chunks; i++) drive_of[i] = dist(rng);
  }
  std::vector<std::vector<size_t>> drive_chunks(num_drives);
  for (size_t i = 0; i < num_chunks; i++)
    drive_chunks[drive_of[i]].push_back(i);
  std::vector<size_t> slot_of(num_chunks);
  for (size_t d = 0; d < num_drives; d++)
    for (size_t s = 0; s < drive_chunks[d].size(); s++)
      slot_of[drive_chunks[d][s]] = s;

  // Create + size each destination drive file so io_uring can write any slot.
  std::vector<std::string> filenames(num_drives);
  parlay::parallel_for(
      0, num_drives,
      [&](size_t d) {
        filenames[d] = GetFileName(result_prefix, d);
        const size_t file_size = drive_chunks[d].size() * CHUNK_SIZE;
        if (file_size == 0) return;
        int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        SYSCALL(fd);
        if (fallocate(fd, 0, 0, (off_t)file_size) != 0)
          SYSCALL(ftruncate(fd, (off_t)file_size));
        SYSCALL(close(fd));
      },
      /*granularity=*/1);

  // Output descriptors: fresh file + slot offset; last chunk may be partial.
  std::vector<chunk> chunks(num_chunks);
  for (size_t i = 0; i < num_chunks; i++) {
    const size_t start = i * ept;
    const size_t count = std::min(ept, n - start);
    chunks[i] = {filenames[drive_of[i]], slot_of[i] * CHUNK_SIZE,
                 count * sizeof(T), i};
  }

  UnorderedWriterConfig wcfg;
  wcfg.num_threads = num_drives;
  wcfg.io_uring_size = 32;
  wcfg.queue_size = 64;
  wcfg.num_files = num_drives;
  UnorderedFileWriter<T> writer;
  writer.Start(filenames, wcfg);

  // Generator pool: each thread walks a strided slice of chunk indices,
  // preads that chunk's bytes from the input file (explicit offset, so the
  // shared fd is safe across threads), zero-pads a partial tail, and hands the
  // buffer to the writer.  Push blocks when the writer queue is full, so the
  // readers throttle to write throughput.
  const size_t num_gen_threads =
      std::min((size_t)parlay::num_workers(), num_chunks);
  parlay::parallel_for(
      0, num_gen_threads,
      [&](size_t t) {
        for (size_t i = t; i < num_chunks; i += num_gen_threads) {
          const size_t start = i * ept;
          const size_t count = std::min(ept, n - start);
          const size_t bytes = count * sizeof(T);

          T* buf = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
          CHECK(buf != nullptr) << "from_file: buffer allocation failed";
          size_t got = 0;
          while (got < bytes) {
            ssize_t r = pread(in_fd, (char*)buf + got, bytes - got,
                              (off_t)(start * sizeof(T) + got));
            SYSCALL(r);
            CHECK(r > 0) << "from_file: unexpected EOF reading " << input_path;
            got += (size_t)r;
          }
          if (bytes < CHUNK_SIZE)
            memset((char*)buf + bytes, 0, CHUNK_SIZE - bytes);

          writer.Push(std::shared_ptr<T>(buf, free), CHUNK_SIZE / sizeof(T),
                      drive_of[i], slot_of[i] * CHUNK_SIZE);
        }
      },
      /*granularity=*/1);

  writer.Wait();
  close(in_fd);
  return {chunks};
}

// simple method to create a chunk_seq from an in-memory seq using tabulate,
// which just returns sequence[i] at each point to create an identical sequence
// on disk.
template <typename Range>
chunk_seq to_chunk_seq(const Range& seq,
                       const std::string& result_prefix = "chunkseq",
                       size_t io_threads = 0) {
  using T = typename Range::value_type;
  return tabulate<T>(
      seq.size(), result_prefix, [&seq](size_t i) { return seq[i]; },
      io_threads);
}

// this exists to be called in parallel
template <typename T = uint64_t, typename F>
chunk_seq sequential_tabulate(size_t n, const std::string& result_prefix, F f) {
  static_assert(CHUNK_SIZE % sizeof(T) == 0,
                "sizeof(T) must divide CHUNK_SIZE for O_DIRECT alignment");
  const size_t ept = CHUNK_SIZE / sizeof(T);
  const size_t num_chunks = (n + ept - 1) / ept;
  if (num_chunks == 0) return {};
  const size_t num_drives = GetSSDList().size();

  // Balls-in-bins drive assignment, then group by drive so each drive file is
  // opened, sized, and filled exactly once.
  std::vector<size_t> drive_of(num_chunks);
  {
    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, num_drives - 1);
    for (size_t i = 0; i < num_chunks; i++) drive_of[i] = dist(rng);
  }
  std::vector<std::vector<size_t>> drive_chunks(num_drives);
  for (size_t i = 0; i < num_chunks; i++)
    drive_chunks[drive_of[i]].push_back(i);

  std::vector<chunk> chunks(num_chunks);
  T* buf = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
  CHECK(buf != nullptr) << "sequential_tabulate: buffer allocation failed";

  for (size_t d = 0; d < num_drives; d++) {
    const std::vector<size_t>& mine = drive_chunks[d];
    if (mine.empty()) continue;

    const std::string filename = GetFileName(result_prefix, d);
    int fd =
        open(filename.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    SYSCALL(fd);
    const size_t file_size = mine.size() * CHUNK_SIZE;
    if (fallocate(fd, 0, 0, (off_t)file_size) != 0)
      SYSCALL(ftruncate(fd, (off_t)file_size));

    // Slot s of this drive's file holds chunk mine[s], so every begin_addr is
    // CHUNK_SIZE-aligned exactly as in tabulate.
    for (size_t s = 0; s < mine.size(); s++) {
      const size_t i = mine[s];
      const size_t start = i * ept;
      const size_t count = std::min(ept, n - start);
      for (size_t j = 0; j < count; j++) buf[j] = f(start + j);
      if (count < ept) memset(buf + count, 0, (ept - count) * sizeof(T));
      SYSCALL(pwrite(fd, buf, CHUNK_SIZE, (off_t)(s * CHUNK_SIZE)));
      chunks[i] = {filename, s * CHUNK_SIZE, count * sizeof(T), i};
    }
    close(fd);
  }

  free(buf);
  return {chunks};
}

// used inside parallel pipelines
// perhaps it would be better to just specify a # of threads allowed for the
// parallel version, but this is simple.
template <typename Range>
chunk_seq sequential_to_chunk_seq(
    const Range& seq, const std::string& result_prefix = "chunkseq") {
  using T = typename Range::value_type;
  return sequential_tabulate<T>(seq.size(), result_prefix,
                                [&seq](size_t i) { return seq[i]; });
}

// Total number of *elements* (not chunks) in the sequence.  O(1): every chunk
// but the last is full.  (Single-element access lives on the struct itself:
// chunk_seq::operator[] and chunk_seq::push_back.)
template <typename T = uint64_t>
size_t size(const chunk_seq& seq) {
  static_assert(CHUNK_SIZE % sizeof(T) == 0,
                "sizeof(T) must divide CHUNK_SIZE");
  if (seq.chunks.empty()) return 0;
  const size_t ept = CHUNK_SIZE / sizeof(T);
  return (seq.chunks.size() - 1) * ept + seq.chunks.back().used / sizeof(T);
}

// This can be thought of as a tabulate between two chunk sequences, or a chunk
// sequence and a set of headers.
//  The per-chunk `used` and `index` are preserved. The head
//  chunk may be partial, so this doesn't densify or verify the
//  every-chunk-but-last-full invariant
inline chunk_seq from_chunks(const parlay::sequence<chunk>& headers,
                             const std::string& result_prefix = "cut_out") {
  const size_t num_chunks = headers.size();
  if (num_chunks == 0) return {};
  const size_t num_drives = GetSSDList().size();

  // Assign each output chunk to a drive (balls-in-bins) and its slot within
  // that drive's file, exactly like tabulate.
  std::vector<size_t> drive_of(num_chunks);
  {
    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, num_drives - 1);
    for (size_t i = 0; i < num_chunks; i++) drive_of[i] = dist(rng);
  }
  std::vector<std::vector<size_t>> drive_chunks(num_drives);
  for (size_t i = 0; i < num_chunks; i++)
    drive_chunks[drive_of[i]].push_back(i);
  std::vector<size_t> slot_of(num_chunks);
  for (size_t d = 0; d < num_drives; d++)
    for (size_t s = 0; s < drive_chunks[d].size(); s++)
      slot_of[drive_chunks[d][s]] = s;

  // Create + size each destination drive file so O_DIRECT writes can land at
  // any slot offset immediately.
  std::vector<std::string> filenames(num_drives);
  parlay::parallel_for(
      0, num_drives,
      [&](size_t d) {
        filenames[d] = GetFileName(result_prefix, d);
        const size_t file_size = drive_chunks[d].size() * CHUNK_SIZE;
        if (file_size == 0) return;
        int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        SYSCALL(fd);
        if (fallocate(fd, 0, 0, (off_t)file_size) != 0)
          SYSCALL(ftruncate(fd, (off_t)file_size));
        SYSCALL(close(fd));
      },
      /*granularity=*/1);

  std::vector<chunk> chunks(num_chunks);
  for (size_t i = 0; i < num_chunks; i++)
    chunks[i] = {filenames[drive_of[i]], slot_of[i] * CHUNK_SIZE,
                 headers[i].used, headers[i].index};

  // Copy each source chunk's bytes into its fresh slot, in parallel.  Read
  // AlignUp(used) into a CHUNK_SIZE buffer (zero-pad the tail so the on-disk
  // block is deterministic) and write a full O_DIRECT-aligned CHUNK_SIZE block.
  parlay::parallel_for(
      0, num_chunks,
      [&](size_t i) {
        const chunk& src = headers[i];
        void* buf = aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
        CHECK(buf != nullptr) << "from_chunks: buffer allocation failed";
        int rfd = open(src.filename.c_str(), O_RDONLY | O_DIRECT);
        SYSCALL(rfd);
        SYSCALL(pread(rfd, buf, AlignUp(src.used), (off_t)src.begin_addr));
        close(rfd);
        if (src.used < CHUNK_SIZE)
          memset((char*)buf + src.used, 0, CHUNK_SIZE - src.used);
        int wfd = open(filenames[drive_of[i]].c_str(), O_WRONLY | O_DIRECT);
        SYSCALL(wfd);
        SYSCALL(pwrite(wfd, buf, CHUNK_SIZE, (off_t)(slot_of[i] * CHUNK_SIZE)));
        close(wfd);
        free(buf);
      },
      /*granularity=*/1);

  return {chunks};
}

}  // namespace plaid

#endif  // CHUNK_SEQ_H
