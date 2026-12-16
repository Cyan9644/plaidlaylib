// Remove duplicates from n keys stored on the SSDs.
//
//   usage: external_uniqueExample [n]
//
// The algorithm is in chunk_unique.h.

#include <algorithm>
#include <iostream>

#include "ChunkSequence/examples/chunk_unique.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);

  // Draw from n/4 values, so each appears about four times.
  const uint64_t range = std::max<uint64_t>(1, n / 4);
  auto key_at = [range](size_t i) { return parlay::hash64(i) % range; };

  chunk_seq keys = plaid::tabulate<uint64_t>(n, "eu_in", key_at);
  chunk_seq distinct = plaid::unique<uint64_t>(keys, "eu_res");
  std::cout << count_elements<uint64_t>(distinct) << " distinct keys of " << n
            << "\n";

  bool ok = true;
  if (can_check_in_memory(24 * n)) {
    // The output is in hash order, so sort it before comparing.
    auto got = parlay::sort(plaid::materialize<uint64_t>(distinct));
    auto expected = parlay::unique(parlay::sort(parlay::tabulate(n, key_at)));
    ok = report_check("parlay sort + unique", got == expected);
  }

  remove_drive_files({"eu_in", "eu_res"});
  return ok ? 0 : 1;
}
