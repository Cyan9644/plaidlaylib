// Find every occurrence of a pattern in a text stored on the SSDs, with
// Knuth-Morris-Pratt.
//
//   usage: kmpExample [n] [m]     n = text length, m = pattern length
//
// The algorithm is in chunk_kmp.h: a flat_map over chunks, where each
// chunk also sees the start of the next one so that matches crossing a chunk
// boundary are found.

#include <iostream>
#include <string>

#include "ChunkSequence/examples/chunk_kmp.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"
#include "parlaylib-examples/knuth_morris_pratt.h"

static char text_at(size_t i) { return (char)('a' + parlay::hash64(i) % 4); }

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);
  const size_t m = (argc > 2) ? std::stoull(argv[2]) : 16;

  // The pattern is the start of the text, so there is at least one match.
  std::string pattern(m, ' ');
  for (size_t i = 0; i < m; i++) pattern[i] = text_at(i);

  chunk_seq text = plaid::tabulate<char>(n, "kmp_text", text_at);
  chunk_seq matches = plaid::ChunkKmp<char>(text, "kmp_out", pattern);
  std::cout << count_elements<uint64_t>(matches) << " matches of \"" << pattern
            << "\"\n";

  bool ok = true;
  if (can_check_in_memory(2 * n)) {
    auto text_mem = parlay::tabulate(n, text_at);
    auto pattern_mem = parlay::tabulate(m, text_at);
    ok = report_check("parlay knuth_morris_pratt",
                      same_contents<uint64_t>(
                          matches, knuth_morris_pratt(text_mem, pattern_mem)));
  }

  remove_drive_files({"kmp_text", "kmp_out"});
  return ok ? 0 : 1;
}
