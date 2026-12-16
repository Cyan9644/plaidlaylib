// access.h -- reading a piece of a chunk_seq rather than streaming all of it.
//
//   sequential_cut_no_compression   copy out elements [start, end)
//   scan_size / scan_find           look up single elements by position
//
// These are less polished than the primitives; they exist for the algorithms
// that sample a sequence or slice it.

#ifndef PLAID_INTERNAL_ACCESS_H
#define PLAID_INTERNAL_ACCESS_H

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "absl/log/check.h"
#include "parlay/sequence.h"
#include "utils/file_utils.h"

namespace plaid {

// Copy elements [start_index, end_index) into a new sequence; the input is not
// modified.  Whole chunks in the middle are copied as they are.  The first and
// last chunk may be cut mid-chunk, so each is first rewritten to an aligned
// scratch file ("_cut_start" / "_cut_end").
//
// "No compression": the first chunk of the result may be partial, so it breaks
// the dense-except-last invariant.
template <typename T>
chunk_seq sequential_cut_no_compression(const chunk_seq& seq,
                                        size_t start_index, size_t end_index) {
  if (end_index > (size<T>(seq)) ||
      start_index >= end_index) {  // start_index is size_t unsigned
    return {};
  }
  // we could allocate this perfectly if we computed a scan over the chunk
  // headers, but I don't think it's worth it
  parlay::sequence<chunk> chunk_headers;
  size_t tracker = start_index;
  size_t counter = 0;
  size_t index_counter = 0;
  while (index_counter < seq.chunks.size() &&
         counter + (seq.chunks[index_counter].used / sizeof(T)) < start_index) {
    // this could be more simply implemented with a single tracker
    counter += seq.chunks[index_counter].used / sizeof(T);
    tracker -= seq.chunks[index_counter].used / sizeof(T);
    index_counter++;
  }
  // we have now found the correct chunk for the start
  T* buff = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
  int fd1 =
      open(seq.chunks[index_counter].filename.c_str(), O_RDONLY | O_DIRECT);
  // A failed open() (e.g. EMFILE under fd pressure) must not silently flow into
  // the pread below as fd == -1 -- SYSCALL only logs, it isn't fatal, so that
  // used to corrupt this chunk's size/offset bookkeeping instead of failing
  // loudly here.
  CHECK(fd1 >= 0) << "sequential_cut_no_compression: open failed for "
                  << seq.chunks[index_counter].filename << ": "
                  << std::strerror(errno);
  // seq.chunks[index_counter].used/sizeof(T) - tracker is the #of elements used
  // in the block - the expected start position of the first index we want to
  // see, which means we need to read size of the difference between the two to
  // get all the data from start to end
  SYSCALL(pread(fd1, buff, AlignUp(seq.chunks[index_counter].used),
                (off_t)seq.chunks[index_counter].begin_addr));
  memmove(buff, buff + tracker,
          (seq.chunks[index_counter].used / sizeof(T) - tracker) * sizeof(T));
  // Distinct suffix from the end seam below: if the start and end chunks land
  // on the same drive their base filenames are identical, so a shared "_cut"
  // suffix would make both seams write offset 0 of the same file and clobber
  // each other.
  std::string start_cut = seq.chunks[index_counter].filename + "_cut_start";

  int fd1_filename1 =
      open(start_cut.c_str(), O_WRONLY | O_DIRECT | O_CREAT, 0644);
  SYSCALL(
      pwrite(fd1_filename1, buff,
             AlignUp((seq.chunks[index_counter].used / sizeof(T) - tracker) *
                     sizeof(T)),
             (off_t)0));

  close(fd1);
  close(fd1_filename1);
  chunk start_chunk;
  start_chunk.filename = start_cut;
  start_chunk.begin_addr = (0);
  start_chunk.used =
      (seq.chunks[index_counter].used / sizeof(T) - tracker) * sizeof(T);
  start_chunk.index = 0;

  counter += seq.chunks[index_counter].used / sizeof(T);
  index_counter++;

  tracker = end_index - counter;
  chunk_headers.push_back(start_chunk);
  while (index_counter < seq.chunks.size() &&
         counter + (seq.chunks[index_counter].used / sizeof(T)) < end_index) {
    // this could be more simply implemented with a single tracker
    counter += seq.chunks[index_counter].used / sizeof(T);
    tracker -= seq.chunks[index_counter].used / sizeof(T);
    chunk_headers.push_back(seq.chunks[index_counter]);
    index_counter++;
  }
  // we have now reached the end chunk, so we need potentially just the first
  // part of it.

  // we're allocating a new buffer because eventually we want these start/end
  // chunks things to be in a parallel do
  T* buf = (T*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, CHUNK_SIZE);
  int fd =
      open(seq.chunks[index_counter].filename.c_str(), O_RDONLY | O_DIRECT);
  CHECK(fd >= 0) << "sequential_cut_no_compression: open failed for "
                 << seq.chunks[index_counter].filename << ": "
                 << std::strerror(errno);

  SYSCALL(pread(fd, buf, AlignUp(tracker * sizeof(T)),
                (off_t)seq.chunks[index_counter].begin_addr));

  std::string end_cut = seq.chunks[index_counter].filename + "_cut_end";
  int fd_filename = open(end_cut.c_str(), O_WRONLY | O_DIRECT | O_CREAT, 0644);
  SYSCALL(pwrite(fd_filename, buf, AlignUp(tracker * sizeof(T)), (off_t)0));
  close(fd);
  close(fd_filename);
  chunk end_chunk;
  end_chunk.filename = end_cut;
  end_chunk.begin_addr = 0;
  end_chunk.used = tracker * sizeof(T);
  end_chunk.index = chunk_headers.size();

  chunk_headers.push_back(end_chunk);

  chunk_seq sequence = from_chunks(chunk_headers);
  free(buf);
  free(buff);
  return sequence;
}

}  // namespace plaid

// the goal of this method is to compute a scan over the number of elements
// actually used in a sequence, which allows us to more efficiently search the
// external sequence. This is sequential for now.
namespace plaid {
template <typename T>
void scan_size(const chunk_seq& seq, parlay::sequence<size_t>& pseq) {
  size_t acc = 0;
  for (size_t i = 0; i < seq.chunks.size(); i++) {
    pseq[i] = acc;
    acc += seq.chunks[i].used / sizeof(T);
  }
}

template <typename T>
T scan_find(const chunk_seq& seq, const parlay::sequence<size_t>& pseq,
            size_t g) {
  const size_t res =
      std::upper_bound(pseq.begin(), pseq.end(), g) - pseq.begin() - 1;
  const auto& c = seq.chunks[res];
  const size_t local = g - pseq[res];

  // We want one element, so read only the O_DIRECT-aligned block that holds it
  // rather than the whole CHUNK_SIZE chunk.  This cuts the per-pivot I/O by
  // ~CHUNK_SIZE/O_DIRECT_MULTIPLE (e.g. 4 MiB -> 4 KiB); with 31*8 pivot probes
  // that is the difference between ~GiB and ~MiB of reads for the sample phase.
  const size_t byte_off = c.begin_addr + local * sizeof(T);
  const size_t aligned_off = AlignDown(byte_off);
  const size_t delta = byte_off - aligned_off;  // element's offset in block
  const size_t read_len = AlignUp(delta + sizeof(T));

  char* buf = (char*)aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT, read_len);
  CHECK(buf != nullptr) << "allocation wrong";
  int fd = open(c.filename.c_str(), O_DIRECT | O_RDONLY);
  SYSCALL(fd);
  SYSCALL(pread(fd, buf, read_len, (off_t)aligned_off));
  close(fd);
  T val;
  std::memcpy(&val, buf + delta, sizeof(T));
  free(buf);
  return val;
}

}  // namespace plaid

#endif  // PLAID_INTERNAL_ACCESS_H
