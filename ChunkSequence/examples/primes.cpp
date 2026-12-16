// Find all primes up to n, writing them to the SSDs.
//
//   usage: primesExample [n] [out_path]
//     out_path   also copy the primes to one local file, as packed uint64_t
//
// The algorithm is in chunk_primes.h.

#include "parlaylib-examples/primes.h"

#include <iostream>
#include <string>

#include "ChunkSequence/examples/chunk_primes.h"
#include "ChunkSequence/examples/example_utils.h"

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);
  const std::string out_path = (argc > 2) ? argv[2] : "";

  chunk_seq result = chunk_primes(n, "primes");
  const size_t count = count_elements<uint64_t>(result);
  std::cout << count << " primes up to " << n;
  if (count > 0) std::cout << "; the last is " << result[count - 1];
  std::cout << "\n";

  bool ok = true;
  if (can_check_in_memory(10 * n))
    ok = report_check("parlay primes",
                      same_contents<uint64_t>(result, primes((long)n)));

  if (!out_path.empty()) result.consolidate(out_path);
  remove_drive_files({"primes"});
  return ok ? 0 : 1;
}
