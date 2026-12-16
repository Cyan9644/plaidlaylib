// Sort n keys stored on the SSDs.
//
//   usage: samplesortExample [n]
//
// Sorting is a library primitive: see plaid::sample_sort in Primitives/sort.h,
// which is itself written with other primitives.

#include <iostream>

#include "ChunkSequence/Primitives/sort.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"

static uint64_t key_at(size_t i) { return parlay::hash64(i); }

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);

  chunk_seq keys = plaid::tabulate<uint64_t>(n, "ss_in", key_at);
  chunk_seq sorted = plaid::sample_sort<uint64_t>(keys);
  std::cout << "sorted " << count_elements<uint64_t>(sorted) << " keys\n";

  bool ok = true;
  if (can_check_in_memory(32 * n))
    ok = report_check("parlay::sort",
                      same_contents<uint64_t>(
                          sorted, parlay::sort(parlay::tabulate(n, key_at))));

  remove_drive_files({"ss_in", "ss_bucket_", "ss_base_"});
  return ok ? 0 : 1;
}
