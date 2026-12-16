// Add two big integers stored on the SSDs.
//
//   usage: bigint_addExample [n]     n = number of 64-bit limbs
//
// The algorithm is in chunk_bigint_add.h: zip, map, scan and map, fused so that
// only the result is written to disk.

#include <iostream>

#include "ChunkSequence/examples/chunk_bigint_add.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"

using digit = plaid::bigint_detail::digit;

static digit limb_a(size_t i) { return parlay::hash64(i); }
static digit limb_b(size_t i) {
  return parlay::hash64(i ^ 0x9e3779b97f4a7c15ULL);
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);

  chunk_seq a = plaid::tabulate<digit>(n, "bi_a", limb_a);
  chunk_seq b = plaid::tabulate<digit>(n, "bi_b", limb_b);

  chunk_seq sum = plaid::ChunkBigIntAdd(a, b, "bi_sum");
  std::cout << count_elements<digit>(sum) << " limbs in the sum\n";

  bool ok = true;
  if (can_check_in_memory(5 * n * sizeof(digit))) {
    auto sum_mem = plaid::bigint_reference::add(parlay::tabulate(n, limb_a),
                                                parlay::tabulate(n, limb_b));
    ok = report_check("in-memory add", same_contents<digit>(sum, sum_mem));
  }

  remove_drive_files({"bi_a", "bi_b", "bi_sum"});
  return ok ? 0 : 1;
}
