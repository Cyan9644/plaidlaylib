// chunk_unique.h -- remove duplicates from an out-of-core sequence.
//
// Hash every element to a bucket, so identical elements land in the same one,
// then deduplicate each bucket in DRAM.  The result is in bucket order, not
// sorted order.

#ifndef CHUNK_UNIQUE_H
#define CHUNK_UNIQUE_H

#include <parlay/parallel.h>
#include <parlay/primitives.h>

#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "ChunkSequence/Primitives/delayed.h"
#include "ChunkSequence/Primitives/primitives.h"
#include "ChunkSequence/Primitives/sort.h"
#include "configs.h"

namespace plaid {

template <typename T = uint64_t, typename Hash = std::hash<T>,
          typename Less = std::less<>>
chunk_seq unique(const chunk_seq& seq, const std::string& result_prefix,
                 size_t num_buckets = 0, Hash hash = {}, Less less = {}) {
  if (seq.chunks.empty()) return {};
  if (num_buckets == 0) {  // aim for ~128 MB per bucket
    const size_t bytes = get_used_bytes(seq);
    const size_t min_buckets =
        std::max(1UL, 4 * parlay::num_workers() * bytes / MAIN_MEMORY_SIZE);
    const size_t max_buckets =
        std::max(1UL, std::min(bytes / sizeof(T), bytes / O_DIRECT_MULTIPLE));
    num_buckets =
        std::max(std::min(bytes / (1UL << 27), max_buckets), min_buckets) + 1;
  }

  namespace d = plaid::delayed;
  auto ids = d::map(d::delay<T>(seq), [hash, num_buckets](T v) {
    return std::pair<T, size_t>{v, (size_t)(hash(v) % num_buckets)};
  });
  std::vector<chunk_seq> buckets(num_buckets);
  plaid::count_sort(ids, num_buckets, buckets, result_prefix);

  parlay::parallel_for(0, num_buckets, [&](size_t b) {
    if (buckets[b].chunks.empty()) return;
    auto vals = plaid::sequential_materialize<T>(buckets[b]);
    parlay::sort_inplace(vals, less);
    vals.resize(std::unique(vals.begin(), vals.end()) - vals.begin());
    buckets[b] = plaid::sequential_to_chunk_seq(
        vals, result_prefix + "_u" + std::to_string(b));
  });

  return plaid::flatten(buckets);
}

}  // namespace plaid

#endif  // CHUNK_UNIQUE_H
