// example_utils.h -- small helpers shared by the example programs.

#ifndef EXAMPLE_UTILS_H
#define EXAMPLE_UTILS_H

#include <algorithm>
#include <iostream>
#include <string>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "ChunkSequence/Primitives/primitives.h"
#include "utils/drive_files.h"
#include "utils/file_utils.h"

// The first command-line argument, or `default_n` if there isn't one.
inline size_t size_arg(int argc, char* argv[], size_t default_n = 1'000'000) {
  return argc > 1 ? std::stoull(argv[1]) : default_n;
}

// Whether there is room to repeat the computation in DRAM and compare.  The
// examples work at any size; only this check needs the data to fit.
inline bool can_check_in_memory(size_t bytes) {
  if (bytes <= AvailablePhysicalMemoryBytes() / 2) return true;
  std::cout << "too large to check against an in-memory version\n";
  return false;
}

// Print the outcome of a check against an in-memory version, and return it.
inline bool report_check(const std::string& reference, bool ok) {
  std::cout << (ok ? "matches " : "*** DIFFERS FROM ") << reference << "\n";
  return ok;
}

// Whether a sequence on disk holds exactly the elements of `expected`.
template <typename T, typename Seq>
bool same_contents(const chunk_seq& on_disk, const Seq& expected) {
  auto got = plaid::materialize<T>(on_disk);
  return got.size() == expected.size() &&
         std::equal(got.begin(), got.end(), expected.begin(),
                    [](const T& a, const auto& b) { return a == (T)b; });
}

// Number of elements stored, also for sequences whose inner chunks are partial.
template <typename T>
size_t count_elements(const chunk_seq& seq) {
  return plaid::get_used_bytes(seq) / sizeof(T);
}

#endif  // EXAMPLE_UTILS_H
