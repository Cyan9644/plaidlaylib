// One short demo per primitive, each checked against Parlay's version.
//
//   usage: primitive_demosExample <primitive> [n]
//
// Run without arguments to list the primitives.

#include <algorithm>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/delayed.h"
#include "ChunkSequence/Primitives/internal/access.h"
#include "ChunkSequence/Primitives/primitives.h"
#include "ChunkSequence/Primitives/sort.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/monoid.h"
#include "parlay/primitives.h"

static uint64_t elem_at(size_t i) { return parlay::hash64(i); }

// Each demo takes n and returns whether its check passed.  All of them build
// their input under "demo_in" and write results under "demo_out"; main()
// removes both afterwards.

static bool demo_map(size_t n) {
  auto f = [](uint64_t x) { return 2 * x + 1; };
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  chunk_seq out = plaid::map<uint64_t>(in, "demo_out", f);

  if (!can_check_in_memory(24 * n)) return true;
  auto expected = parlay::map(parlay::tabulate(n, elem_at), f);
  return report_check("parlay::map", same_contents<uint64_t>(out, expected));
}

static bool demo_reduce(size_t n) {
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  uint64_t sum = plaid::reduce<uint64_t>(in, parlay::plus<uint64_t>());
  std::cout << "sum = " << sum << "\n";

  if (!can_check_in_memory(8 * n)) return true;
  return report_check("parlay::reduce",
                      sum == parlay::reduce(parlay::tabulate(n, elem_at)));
}

static bool demo_scan(size_t n) {
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  auto [out, total] =
      plaid::scan<uint64_t>(in, "demo_out", parlay::plus<uint64_t>());
  std::cout << "total = " << total << "\n";

  if (!can_check_in_memory(24 * n)) return true;
  auto [expected, expected_total] = parlay::scan(parlay::tabulate(n, elem_at));
  return report_check(
      "parlay::scan",
      total == expected_total && same_contents<uint64_t>(out, expected));
}

static bool demo_tabulate(size_t n) {
  auto f = [](size_t i) { return (uint64_t)(i * i + 1); };
  chunk_seq out = plaid::tabulate<uint64_t>(n, "demo_out", f);

  if (!can_check_in_memory(16 * n)) return true;
  return report_check("parlay::tabulate",
                      same_contents<uint64_t>(out, parlay::tabulate(n, f)));
}

// The same output as demo_tabulate, one block of indices at a time.  Useful
// when a block can produce any number of elements; see chunk_primes.h.
static bool demo_flat_tabulate(size_t n) {
  auto f = [](size_t i) { return (uint64_t)(i * i + 1); };
  chunk_seq out = plaid::flat_tabulate<uint64_t>(
      n, "demo_out", [&](size_t start, size_t end) {
        return parlay::tabulate(end - start,
                                [&](size_t i) { return f(start + i); });
      });

  if (!can_check_in_memory(16 * n)) return true;
  return report_check("parlay::tabulate",
                      same_contents<uint64_t>(out, parlay::tabulate(n, f)));
}

// A dot product.  zip and map are lazy, so this is one read of each input and
// no writes.
static bool demo_zip(size_t n) {
  auto b_at = [](size_t i) { return elem_at(i + 1); };
  chunk_seq a = plaid::tabulate<uint64_t>(n, "demo_in_a", elem_at);
  chunk_seq b = plaid::tabulate<uint64_t>(n, "demo_in_b", b_at);

  namespace d = plaid::delayed;
  auto products = d::map(d::zip(d::delay(a), d::delay(b)),
                         [](auto p) { return p.first * p.second; });
  uint64_t dot = d::reduce(products, parlay::plus<uint64_t>());
  std::cout << "dot product = " << dot << "\n";

  if (!can_check_in_memory(16 * n)) return true;
  auto a_mem = parlay::tabulate(n, elem_at);
  auto b_mem = parlay::tabulate(n, b_at);
  return report_check(
      "parlay", dot == parlay::reduce(parlay::delayed_tabulate(
                           n, [&](size_t i) { return a_mem[i] * b_mem[i]; })));
}

static bool demo_filter(size_t n) {
  auto is_even = [](uint64_t x) { return x % 2 == 0; };
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  chunk_seq out = plaid::filter<uint64_t>(in, "demo_out", is_even);
  std::cout << "kept " << count_elements<uint64_t>(out) << " of " << n << "\n";

  if (!can_check_in_memory(24 * n)) return true;
  auto expected = parlay::filter(parlay::tabulate(n, elem_at), is_even);
  return report_check("parlay::filter", same_contents<uint64_t>(out, expected));
}

static bool demo_pack(size_t n) {
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  auto flags = parlay::tabulate(n, [](size_t i) -> bool { return i % 3 != 0; });
  chunk_seq out = plaid::pack<uint64_t>(in, "demo_out", flags);
  std::cout << "kept " << count_elements<uint64_t>(out) << " of " << n << "\n";

  if (!can_check_in_memory(24 * n)) return true;
  auto expected = parlay::pack(parlay::tabulate(n, elem_at), flags);
  return report_check("parlay::pack", same_contents<uint64_t>(out, expected));
}

static bool demo_group_by_index(size_t n) {
  constexpr size_t num_buckets = 64;
  auto key_at = [](size_t i) { return elem_at(i) % num_buckets; };
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", key_at);
  std::vector<chunk_seq> buckets = plaid::group_by_index<uint64_t>(
      in, num_buckets, "demo_out", [](uint64_t key) { return (size_t)key; });

  if (!can_check_in_memory(24 * n)) return true;
  // Order within a bucket is not preserved, but here a bucket's elements are
  // all equal, so the buckets in order are the sorted input.
  auto expected = parlay::sort(parlay::tabulate(n, key_at));
  return report_check("parlay::sort", same_contents<uint64_t>(
                                          plaid::flatten(buckets), expected));
}

static bool demo_histogram_by_index(size_t n) {
  constexpr size_t num_buckets = 4096;
  auto id_at = [](size_t i) { return elem_at(i) % num_buckets; };
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", id_at);
  auto counts = plaid::histogram_by_index<uint64_t>(in, num_buckets);

  if (!can_check_in_memory(16 * n)) return true;
  auto expected =
      parlay::histogram_by_index(parlay::tabulate(n, id_at), num_buckets);
  return report_check("parlay::histogram_by_index",
                      std::equal(counts.begin(), counts.end(), expected.begin(),
                                 expected.end()));
}

// Copies out the middle half.
static bool demo_cut(size_t n) {
  const size_t start = n / 4, end = 3 * n / 4;
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  chunk_seq out =
      plaid::sequential_cut_no_compression<uint64_t>(in, start, end);

  bool ok = true;
  if (can_check_in_memory(24 * n)) {
    auto in_mem = parlay::tabulate(n, elem_at);
    ok = report_check("parlay cut",
                      same_contents<uint64_t>(out, in_mem.cut(start, end)));
  }
  remove_drive_files({"cut_out"});  // cut chooses its own output name
  return ok;
}

static bool demo_random_shuffle(size_t n) {
  chunk_seq in = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  chunk_seq out = plaid::random_shuffle<uint64_t>(in, "demo_out");

  if (!can_check_in_memory(32 * n)) return true;
  // The order is random, so check that nothing was lost or duplicated.
  auto got = parlay::sort(plaid::materialize<uint64_t>(out));
  return report_check("the input, as a set",
                      got == parlay::sort(parlay::tabulate(n, elem_at)));
}

static bool demo_reverse(size_t n) {
  chunk_seq seq = plaid::tabulate<uint64_t>(n, "demo_in", elem_at);
  plaid::reverse<uint64_t>(seq);  // in place

  if (!can_check_in_memory(24 * n)) return true;
  auto expected = parlay::reverse(parlay::tabulate(n, elem_at));
  return report_check("parlay::reverse",
                      same_contents<uint64_t>(seq, expected));
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  static const std::map<std::string, bool (*)(size_t)> demos = {
      {"map", demo_map},
      {"reduce", demo_reduce},
      {"scan", demo_scan},
      {"tabulate", demo_tabulate},
      {"flat_tabulate", demo_flat_tabulate},
      {"zip", demo_zip},
      {"filter", demo_filter},
      {"pack", demo_pack},
      {"group_by_index", demo_group_by_index},
      {"histogram_by_index", demo_histogram_by_index},
      {"cut", demo_cut},
      {"random_shuffle", demo_random_shuffle},
      {"reverse", demo_reverse},
  };
  auto demo = demos.find(argc > 1 ? argv[1] : "");
  if (demo == demos.end()) {
    std::cerr << "usage: primitive_demosExample <primitive> [n]\nprimitives:";
    for (const auto& [name, run] : demos) std::cerr << " " << name;
    std::cerr << "\n";
    return 2;
  }
  const bool ok = demo->second(size_arg(argc - 1, argv + 1));
  remove_drive_files({"demo_in", "demo_out"});
  return ok ? 0 : 1;
}
