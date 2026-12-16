// Find the upper convex hull of points stored on the SSDs.
//
//   usage: convex_hullExample [n]
//
// The algorithm is in chunk_convex_hull.h: quickhull, streaming the point cloud
// off the drives until what remains fits in DRAM.

#include <algorithm>
#include <iostream>
#include <vector>

#include "ChunkSequence/examples/chunk_convex_hull.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"
#include "parlaylib-examples/quickhull.h"

using plaid::hpoint;

// Uniform points in the unit square.
static hpoint point_at(size_t i) {
  const double inv = 1.0 / 18446744073709551616.0;  // 1 / 2^64
  return hpoint{parlay::hash64(2 * i) * inv, parlay::hash64(2 * i + 1) * inv, i,
                0};
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);

  // Regions at most this large are finished in DRAM.  Keep it small: streaming
  // discards interior points at the speed of the drives, which is faster than
  // an in-memory quickhull over billions of points.
  const size_t dram_budget =
      std::min<size_t>(size_t(4) << 30, AvailablePhysicalMemoryBytes() / 8);

  chunk_seq points = plaid::tabulate<hpoint>(n, "ch_in", point_at);
  std::vector<uint64_t> hull = plaid::UpperHull(points, dram_budget);
  std::cout << hull.size() << " hull vertices\n";

  bool ok = true;
  // Parlay's version indexes with int, so it cannot check 2^31 points or more.
  if (n < (size_t(1) << 31) && can_check_in_memory(n * sizeof(hpoint))) {
    pointseq points_mem = parlay::tabulate(n, [](size_t i) {
      hpoint p = point_at(i);
      return point{p.x, p.y};
    });
    intseq hull_mem = upper_hull(points_mem);
    ok = report_check(
        "parlay upper_hull",
        hull.size() == hull_mem.size() &&
            std::equal(hull.begin(), hull.end(), hull_mem.begin(),
                       [](uint64_t a, int b) { return a == (uint64_t)b; }));
  }

  remove_drive_files({"ch_in"});
  return ok ? 0 : 1;
}
