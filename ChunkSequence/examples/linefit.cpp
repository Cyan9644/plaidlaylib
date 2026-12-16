// Fit a line to points stored on the SSDs.
//
//   usage: linefitExample [n]
//
// The algorithm is in chunk_linefit.h; it is Parlay's, unchanged.

#include "parlaylib-examples/linefit.h"

#include <cmath>
#include <iostream>
#include <random>

#include "ChunkSequence/examples/chunk_linefit.h"
#include "ChunkSequence/examples/example_utils.h"
#include "parlay/primitives.h"
#include "parlay/random.h"

// The points lie exactly on y = 1 + x.
static double x_at(size_t i) {
  parlay::random_generator gen;
  auto r = gen[i];
  return std::uniform_real_distribution<double>(0.0, 1.0)(r);
}
static double y_at(size_t i) { return 1.0 + x_at(i); }

// The two versions add the same numbers in different orders, so their floating-
// point results are close rather than identical.
static bool close(double a, double b) {
  return std::fabs(a - b) <= 1e-6 * std::max(1.0, std::fabs(b));
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n = size_arg(argc, argv);

  chunk_seq x = plaid::tabulate<double>(n, "lf_x", x_at);
  chunk_seq y = plaid::tabulate<double>(n, "lf_y", y_at);

  auto [offset, slope] = plaid::linefit(x, y);
  std::cout << "offset = " << offset << "  slope = " << slope << "\n";

  bool ok = true;
  if (can_check_in_memory(16 * n)) {
    auto points =
        parlay::tabulate(n, [](size_t i) { return point(x_at(i), y_at(i)); });
    auto [offset_mem, slope_mem] = linefit(points);
    ok = report_check("parlay linefit",
                      close(offset, offset_mem) && close(slope, slope_mem));
  }

  remove_drive_files({"lf_x", "lf_y"});
  return ok ? 0 : 1;
}
