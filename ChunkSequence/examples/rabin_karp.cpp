// Find every occurrence of a pattern in a text stored on the SSDs, with
// the Rabin-Karp rolling hash.
//
//   usage: rabin_karpExample [n] [m]     n = text length, m = pattern length
//
// The algorithm is in chunk_rabin_karp.h: a flat_map over chunks, where each
// chunk also sees the start of the next one so that matches crossing a chunk
// boundary are found.

#include <iostream>
#include <string>

#include "ChunkSequence/examples/chunk_rabin_karp.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"

static char text_at(size_t i) { return (char)('a' + parlay::hash64(i) % 4); }

// The same rolling-hash search over a text in DRAM, for the check.
static parlay::sequence<uint64_t> in_mem_rabin_karp(
    const parlay::sequence<char>& text, const parlay::sequence<char>& pattern) {
  namespace d = plaid::detail;
  const long n = (long)text.size(), m = (long)pattern.size();
  if (m == 0 || n < m) return {};

  // x, x^(m-1), pattern hash: computed as in ChunkRabinKarp.
  const d::field x(500000000);
  d::field x_m1(1);
  for (long i = 0; i < m - 1; i++) x_m1 = x_m1 * x;
  d::field ph(0);
  for (long i = 0; i < m; i++)
    ph = ph * x + d::field((unsigned int)(unsigned char)pattern[i]);

  const long block = (long)(CHUNK_SIZE / sizeof(char));  // mirror one chunk
  const long nb_blocks = (n + block - 1) / block;
  auto per_block = parlay::tabulate(nb_blocks, [&](long b) {
    const long start = b * block;
    const long len = std::min(block, n - start);
    const long ov = std::min<long>(m - 1, n - (start + len));
    parlay::sequence<uint64_t> out;
    d::RkScanChunk<char>(text.data() + start, len, text.data() + start + len,
                         ov, pattern.data(), m, ph, x, x_m1, (uint64_t)start,
                         out);
    return out;
  });
  return parlay::flatten(per_block);
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);
  const size_t m = (argc > 2) ? std::stoull(argv[2]) : 16;

  // The pattern is the start of the text, so there is at least one match.
  std::string pattern(m, ' ');
  for (size_t i = 0; i < m; i++) pattern[i] = text_at(i);

  chunk_seq text = plaid::tabulate<char>(n, "rk_text", text_at);
  chunk_seq matches = plaid::ChunkRabinKarp<char>(text, "rk_out", pattern);
  std::cout << count_elements<uint64_t>(matches) << " matches of \"" << pattern
            << "\"\n";

  bool ok = true;
  if (can_check_in_memory(2 * n)) {
    auto text_mem = parlay::tabulate(n, text_at);
    auto pattern_mem = parlay::tabulate(m, text_at);
    ok = report_check("in-memory Rabin-Karp",
                      same_contents<uint64_t>(
                          matches, in_mem_rabin_karp(text_mem, pattern_mem)));
  }

  remove_drive_files({"rk_text", "rk_out"});
  return ok ? 0 : 1;
}
