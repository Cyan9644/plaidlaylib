# PLAID

The Parallel Library for Asynchronous I/O Devices (PLAID) is a C++ library for
computing on data that lives across an array of SSDs because it does not fit in
memory. It provides the sequence operations of
[ParlayLib](https://github.com/cmuparlay/parlaylib) (`map`, `reduce`, `scan`,
`filter`, sorting and so on) for sequences stored on disk. The I/O goes through
`io_uring` and is spread over all the drives, so programs never deal with files,
offsets or drives themselves.

## Start here

Three examples show what the library does well, where it falls short, and how it
works underneath.

### 1. A Parlay program that carries over unchanged

[`chunk_linefit.h`](ChunkSequence/examples/chunk_linefit.h) fits a line to a set
of points. Here is the core of it next to ParlayLib's own version:

```cpp
// ParlayLib, in memory                    // PLAID, on the SSDs
                                           auto points = delayed::zip(
                                               delayed::delay<double>(x),
                                               delayed::delay<double>(y));
auto [xsum, ysum] =                        auto [xsum, ysum] =
  parlay::reduce(points, add_points);        delayed::reduce(points, add_points);
double xa = xsum/n, ya = ysum/n;           double xa = xsum/n, ya = ysum/n;

auto tmp = parlay::delayed::map(points,    auto tmp = delayed::map(points,
  [=](point p) {                             [=](point p) {
    auto [x, y] = p;                           auto [x, y] = p;
    double v = x - xa;                         double v = x - xa;
    return point(v * v, v * y); });            return point(v * v, v * y); });
auto [Stt, bb] =                           auto [Stt, bb] =
  parlay::reduce(tmp, add_points);           delayed::reduce(tmp, add_points);
```

(`delayed` on the right is `plaid::delayed`.) The only addition is the `zip`,
because the coordinates are stored as two sequences of `double`.

[`chunk_bigint_add.h`](ChunkSequence/examples/chunk_bigint_add.h) is a longer
example in the same style. It adds two big integers, using a `scan` to propagate
carries, and writes only the result to disk.

### 2. An algorithm that needs a special primitive

[`chunk_bellman_ford.h`](ChunkSequence/examples/chunk_bellman_ford.h) computes
shortest paths over a graph whose edges are on disk. Parlay reduces over each
vertex's edge list separately. Translated directly (`external_bellman_ford`),
that becomes one small read per vertex in every round, which is correct but
impractically slow.

Making it fast (`external_bellman_ford_fast`) took a new primitive,
[`segmented_reduce`](ChunkSequence/helper/segmented_reduce.h), which handles
every vertex in one streaming pass over the edges. It has no Parlay counterpart,
and only the graph code uses it. It is kept apart from the general primitives for
that reason.

### 3. Writing a primitive with io_uring

[`io_uring_filter.h`](ChunkSequence/examples/io_uring_filter.h) is a commented
`filter` written directly on the library's asynchronous reader and writer. Most
primitives have the same structure: read chunks, handle them as they arrive,
write the results. The `io_uring` calls themselves are in `Worker` in
[`reader.h`](ChunkSequence/Primitives/internal/reader.h).

## Building

You need Linux, `g++` with C++17, `cmake`, `git` and `liburing` (`shell.nix`
provides `liburing`).

```bash
make deps       # fetch ParlayLib and Abseil (first time only)
make examples   # build the examples into bin/
make test       # build and run the tests
```

PLAID expects one mounted SSD at each of `/mnt/ssd0` to `/mnt/ssd29`. The number
of drives and the path are `SSD_COUNT` and `SSD_ROOT` in
[`configs.h`](configs.h). To use only some of the drives, pass for example
`--ssd=0,1,2,3` before a program's other arguments. `make check-mounts` warns
about paths that are not mounted drives.

Each example takes a size and checks its answer against an in-memory version when
the data is small enough:

```bash
bin/linefitExample 10000000
bin/primitive_demosExample scan 10000000
```

## Using the library

A sequence on disk is a `chunk_seq`. Primitives come in two kinds:

- **Eager** primitives, in `plaid::`, read their input and write their result to
  the SSDs.
- **Delayed** primitives, in `plaid::delayed::`, do nothing until a `reduce` or
  `force`, and then run the whole chain in one pass. Intermediate results are
  never written, so prefer these for chains of operations.

```cpp
#include "ChunkSequence/Primitives/primitives.h"

chunk_seq squares = plaid::tabulate<uint64_t>(n, "squares",
                                              [](size_t i) { return i * i; });
chunk_seq evens = plaid::filter<uint64_t>(squares, "evens",
                                          [](uint64_t x) { return x % 2 == 0; });

namespace d = plaid::delayed;
auto halves = d::map(d::delay<uint64_t>(evens), [](uint64_t x) { return x / 2; });
uint64_t total = d::reduce(halves, parlay::plus<uint64_t>());
```

### Primitives

| ParlayLib | PLAID eager | PLAID delayed |
|---|---|---|
| `tabulate` | `tabulate` | `tabulate` |
| `map` | `map` | `map` |
| `reduce` | `reduce` | `reduce` |
| `scan` | `scan` | `scan` |
| `filter` | `filter` | `filter`, `lazy_filter` |
| `zip` | | `zip` |
| `pack` | `pack`, `pack_if`, `pack_value` | |
| `flatten(map(...))` | `flat_map` | |
| `flatten(tabulate(...))` | `flat_tabulate` | |
| `flatten` | `flatten` | |
| `find_if` | `find_if` | |
| `histogram_by_index` | `histogram_by_index` | |
| `reverse_inplace` | `reverse` | |
| `sort` | `sample_sort` | |
| `random_shuffle` | `random_shuffle` | |
| | `partition`, `group_by_index`, `group_by_key` | |
| `to_sequence` | `materialize` (into memory) | `materialize` (into memory), `force` (to disk) |

`sample_sort`, `random_shuffle` and the `group_by` functions are in
[`sort.h`](ChunkSequence/Primitives/sort.h), and `tabulate` is in
[`chunk_seq.h`](ChunkSequence/Primitives/chunk_seq.h). The other eager primitives
are in [`primitives.h`](ChunkSequence/Primitives/primitives.h), and the delayed
ones in [`delayed.h`](ChunkSequence/Primitives/delayed.h).

### Differences from ParlayLib

- A `chunk_seq` does not know its element type, so it is given explicitly:
  `plaid::map<uint64_t>(...)`.
- Eager primitives that return a sequence take a prefix for the files they write.
  Reusing a prefix overwrites the earlier files. `iota` always uses the prefix
  `iota`.
- Files stay on the drives until you delete them, for example with
  `remove_drive_files` in [`drive_files.h`](utils/drive_files.h).
- `find_if` returns an index rather than an iterator.
- Monoids must be callable: use `parlay::plus<T>()` or `parlay::binary_op`, not
  `parlay::addm<T>()`.
- `group_by_key` groups by hash, so two keys can share a group. Neither it,
  `group_by_index` nor `partition` preserves the order within a group.

## Limitations

- There is no primitive for reading a matrix by columns.
  [`chunk_fft.h`](ChunkSequence/examples/chunk_fft.h) needs one, so it does that
  part of its I/O by hand.
- Delayed `force` and `filter` only write elements of up to 8 bytes.
- `sample_sort` relies on `std::numeric_limits<T>::max()` sorting last, so it is
  not suitable for structs or for descending order. The graph code uses
  `direct_sample_sort` for this reason.
- The `cut` demo (`primitive_demosExample cut`) is recorded as crashing before
  this cleanup and has not been fixed.

## Layout

```
ChunkSequence/
  Primitives/            the library
    chunk_seq.h            sequences on disk, and how to create them
    primitives.h           eager primitives
    delayed.h              delayed primitives
    sort.h                 sorting, grouping, shuffling
    internal/              the reader, the writer and what connects them
  examples/              <name>.cpp runs the algorithm in chunk_<name>.h
  helper/                graph storage and generation; segmented_reduce
  tests/
configs.h                drive paths and sizes
docs/DESIGN.md           how the library works
```

The other examples are primes, string search (KMP and Rabin-Karp), k-th smallest,
convex hull, sample sort, removing duplicates, and two versions of the FFT.
`primitive_demos.cpp` has a short demo of most primitives.

The benchmark code and the results used in the paper are on the `main` branch, at
commit `40690d8`.

## Credits

Parts of the I/O layer, the sample sort in `direct_samplesort.h` and the
`io_uring` filter are based on Peter's earlier code, and the random shuffle was
originally written by Peter Li. Many algorithms here have been cleaned,
formatted and error-checked with AI programming tools such as Claude Code. This
repository continues
[Parlay_Primitives_for_MultiSSD](https://github.com/Cyan9644/Parlay_Primitives_for_MultiSSD).
