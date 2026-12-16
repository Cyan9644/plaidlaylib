// chunk_linefit.h -- least-squares line fit, the simplest example of a Parlay
// program carried over unchanged.  Compare with parlaylib's examples/linefit.h:
// the body is the same, with parlay:: replaced by plaid::delayed::.

#ifndef CHUNK_LINEFIT_H
#define CHUNK_LINEFIT_H

#include <parlay/primitives.h>

#include <utility>

#include "ChunkSequence/Primitives/chunk_seq.h"
#include "ChunkSequence/Primitives/delayed.h"
#include "ChunkSequence/Primitives/internal/engine.h"

namespace plaid {

using point = std::pair<double, double>;

// an associative operator that adds two points elementwise
auto f = [](point a, point b) {
  return point{a.first + b.first, a.second + b.second};
};
auto add_points = parlay::binary_op(f, point(0, 0));

// Fit a line to the points (x[i], y[i]), returning {intercept, slope}.
// x and y are sequences of doubles of equal length.
auto linefit(const chunk_seq& x, const chunk_seq& y) {
  size_t n = plaid::get_used_bytes(x) / sizeof(double);

  // View the two sequences on disk as one sequence of points.  delay() makes a
  // lazy view of a stored sequence, so nothing is read or written here.
  auto points = plaid::delayed::zip(plaid::delayed::delay<double>(x),
                                    plaid::delayed::delay<double>(y));

  // First pass over the data: the mean of the points.
  auto [xsum, ysum] = plaid::delayed::reduce(points, add_points);
  double xa = xsum / n;
  double ya = ysum / n;

  // Second pass: sum the squared x deviations, and the x deviations times y.
  // The map is lazy too, so its result is never written to disk.
  auto tmp = plaid::delayed::map(points, [=](point p) {
    auto [x, y] = p;
    double v = x - xa;
    return point(v * v, v * y);
  });
  auto [Stt, bb] = plaid::delayed::reduce(tmp, add_points);

  // The fitted line passes through the mean.
  double b = bb / Stt;
  double a = ya - xa * b;
  return point(a, b);
}

}  // namespace plaid

#endif  // CHUNK_LINEFIT_H
