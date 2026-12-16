// io_uring_filter.h -- how to write a primitive by hand on the io_uring reader
// and writer.  Adapted from Peter's filter.
//
// Most primitives have the shape shown here:
//
//   reader threads --> [queue] --> compute --> [queue] --> writer threads
//    (io_uring)                                             (io_uring)
//
// The reader and writer each own a few threads, and each thread owns one
// io_uring ring.  A reader thread repeatedly
//   1. takes a free buffer and fills in a read request (io_uring_prep_read),
//   2. hands a batch of requests to the kernel (io_uring_submit),
//   3. collects whichever reads have finished (io_uring_peek_cqe, or
//      io_uring_wait_cqe when there is nothing else to do) and queues their
//      buffers for the code below.
// That loop is ChunkSequenceReader::Worker in Primitives/internal/reader.h; the
// writer's mirror image is RunFileWriterWorker in Primitives/internal/writer.h.
// Because many reads are in flight at once, across all drives, we never sit
// waiting on one disk access.
//
// This version computes on a single thread to stay readable.  plaid::filter
// does the same job with the computation parallelized too.

#ifndef IO_URING_FILTER_H
#define IO_URING_FILTER_H

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "ChunkSequence/Primitives/internal/reader.h"
#include "ChunkSequence/Primitives/internal/writer.h"
#include "absl/log/check.h"
#include "configs.h"
#include "utils/file_utils.h"

// Keep the elements of `in` that satisfy `pred`, in their original order.
template <typename T, typename Pred>
chunk_seq io_uring_filter(const chunk_seq& in, const std::string& result_prefix,
                          Pred pred) {
  if (in.chunks.empty()) return {};
  constexpr size_t elems_per_chunk = CHUNK_SIZE / sizeof(T);

  // ── reading ───────────────────────────────────────────────────────────────
  // Start() launches the reader threads, which begin reading immediately.
  ChunkSequenceReader<T> reader;
  reader.PrepChunks(in);
  reader.Start();

  // ── writing ───────────────────────────────────────────────────────────────
  // One output file per drive.  The writer does not truncate files, so clear
  // out anything a previous run left behind.
  const size_t num_drives = GetSSDList().size();
  std::vector<std::string> filenames(num_drives);
  for (size_t d = 0; d < num_drives; d++) {
    filenames[d] = GetFileName(result_prefix, d);
    int fd = open(filenames[d].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    SYSCALL(fd);
    SYSCALL(close(fd));
  }
  UnorderedWriterConfig config;
  config.num_files = num_drives;
  config.num_threads = num_drives;
  UnorderedFileWriter<T> writer;
  writer.Start(filenames, config);

  // We bypass the OS page cache (O_DIRECT), which requires aligned buffers.
  auto new_buffer = [] {
    T* p = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
    CHECK(p != nullptr) << "io_uring_filter: buffer allocation failed";
    return p;
  };

  chunk_seq out;
  T* buffer = new_buffer();
  size_t buffered = 0;  // elements in `buffer`

  // Hand `buffer` to the writer and record where it will live.  Push returns
  // without waiting for the disk, and the writer frees the buffer once the
  // write lands.  Chunk k goes to drive k % num_drives, so it is that drive's
  // (k / num_drives)-th chunk.
  auto write_buffer = [&] {
    const size_t k = out.chunks.size();
    const size_t drive = k % num_drives;
    const size_t offset = (k / num_drives) * CHUNK_SIZE;
    // O_DIRECT writes whole blocks, so zero the unused tail of the last chunk.
    // `used` below records how much of it is real data.
    if (buffered < elems_per_chunk)
      memset(buffer + buffered, 0, (elems_per_chunk - buffered) * sizeof(T));
    writer.Push(std::shared_ptr<T>(buffer, free), elems_per_chunk, drive,
                offset);
    out.chunks.push_back({filenames[drive], offset, buffered * sizeof(T), k});
  };

  // ── computing ─────────────────────────────────────────────────────────────
  // Reads finish in whatever order the drives complete them, but a filter must
  // preserve the order of its input.  So finished chunks wait in a min-heap
  // keyed by index, and we process one only when it is the next in line.
  struct Finished {
    T* data;
    size_t size;
    size_t index;
  };
  auto later = [](const Finished& a, const Finished& b) {
    return a.index > b.index;
  };
  std::priority_queue<Finished, std::vector<Finished>, decltype(later)> waiting(
      later);
  size_t next_index = 0;

  while (true) {
    // Poll() blocks until a read finishes, or returns nullptr once every chunk
    // has been delivered.
    auto [data, size, index] = reader.Poll();
    if (data == nullptr) break;
    waiting.push({data, size, index});

    // This chunk may be the one that several later chunks were waiting for.
    while (!waiting.empty() && waiting.top().index == next_index) {
      Finished top = waiting.top();
      waiting.pop();
      next_index++;

      for (size_t i = 0; i < top.size; i++) {
        if (!pred(top.data[i])) continue;
        buffer[buffered++] = top.data[i];
        if (buffered == elems_per_chunk) {
          write_buffer();
          buffer = new_buffer();  // the writer owns the old one now
          buffered = 0;
        }
      }
      // Give the input buffer back so the reader can use it for another chunk.
      reader.allocator.Free(top.data);
    }
  }
  CHECK(waiting.empty()) << "io_uring_filter: a chunk was never delivered";

  if (buffered > 0)
    write_buffer();  // the last chunk, usually partial
  else
    free(buffer);

  writer.Wait();  // block until every write has reached the drives
  return out;
}

#endif  // IO_URING_FILTER_H
