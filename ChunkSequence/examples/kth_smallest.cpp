// Find the k-th smallest of n keys stored on the SSDs.
//
//   usage: kth_smallestExample [n] [k]     k is 0-based; default is the median
//
// The algorithm is in chunk_kth_smallest.h: split the keys into buckets by
// sampled pivots, keep only the bucket holding the answer, and finish in DRAM.

#include "parlaylib-examples/kth_smallest.h"

#include <iostream>

#include "ChunkSequence/examples/chunk_kth_smallest.h"
#include "ChunkSequence/examples/example_utils.h"
#include "absl/log/check.h"
#include "parlay/primitives.h"

static uint64_t key_at(size_t i) { return parlay::hash64(i); }

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);
  const size_t k = (argc > 2) ? std::stoull(argv[2]) : n / 2;
  CHECK(k < n) << "need 0 <= k < n";

  chunk_seq keys = plaid::tabulate<uint64_t>(n, "kth_in", key_at);
  const uint64_t result = plaid::kth_smallest_fast<uint64_t>(keys, (long)k);
  std::cout << "element " << k << " of " << n << " is " << result << "\n";

  bool ok = true;
  if (can_check_in_memory(16 * n))
    ok = report_check(
        "parlay kth_smallest",
        result == kth_smallest(parlay::tabulate(n, key_at), (long)k));

  remove_drive_files({"kth_in"});
  return ok ? 0 : 1;
}
