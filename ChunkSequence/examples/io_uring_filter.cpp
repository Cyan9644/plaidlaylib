// Run the hand-written filter from io_uring_filter.h.
//
//   usage: io_uring_filterExample [n]

#include "ChunkSequence/examples/io_uring_filter.h"

#include <iostream>

#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"

static uint64_t elem_at(size_t i) { return parlay::hash64(i); }
static bool is_even(uint64_t x) { return x % 2 == 0; }

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);

  chunk_seq in = plaid::tabulate<uint64_t>(n, "iuf_in", elem_at);
  chunk_seq out = io_uring_filter<uint64_t>(in, "iuf_out", is_even);
  std::cout << "kept " << count_elements<uint64_t>(out) << " of " << n << "\n";

  bool ok = true;
  if (can_check_in_memory(24 * n))
    ok = report_check(
        "parlay::filter",
        same_contents<uint64_t>(
            out, parlay::filter(parlay::tabulate(n, elem_at), is_even)));

  remove_drive_files({"iuf_in", "iuf_out"});
  return ok ? 0 : 1;
}
