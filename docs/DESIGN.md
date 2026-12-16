# How PLAID works

This is for people changing the library or adding a primitive. To use it, the
[README](../README.md) is enough.

## Data model

```cpp
struct chunk     { std::string filename; size_t begin_addr, used, index; };
struct chunk_seq { std::vector<chunk> chunks; };
```

A `chunk_seq` is a list of 4 MB chunks (`CHUNK_SIZE`), each somewhere in a file on
one of the drives. Only this list is in memory. `used` is the number of bytes of
real data in the chunk.

- **Placement.** Each chunk goes to a random drive, so any pass over a sequence
  uses all of them.
- **Alignment.** I/O uses `O_DIRECT`, which bypasses the page cache and requires
  aligned offsets, sizes and buffers. Chunks start at multiples of `CHUNK_SIZE`,
  and element sizes must divide `CHUNK_SIZE`.
- **Index order.** `chunks[i].index == i`. Reads finish in any order, so every
  primitive restores this before returning.
- **Dense except last.** Every chunk but the last is full, which is what makes
  `plaid::size` and delayed `zip` possible. `reverse`, `flatten`, `sample_sort`,
  `random_shuffle` and `cut` can return sequences that break this rule. Add up
  `used` (`get_used_bytes`) to get their size.

## Reading and writing

`internal/reader.h` and `internal/writer.h` wrap `io_uring`. Each runs a few
threads with one ring per thread and talks to the computation through a blocking
queue. `ChunkSequenceReader::Poll()` returns finished chunks in whatever order the
drives deliver them. `UnorderedFileWriter::Push()` returns before the write is
done. Both queues have a maximum size, which is what limits memory use.

`BucketWriter` handles scattering into many files, as sorting does. It takes 4 KB
pieces per bucket and combines them into writes of at least 1 MB.

## Eager primitives

Most are short functions passed to one of these, in `internal/engine.h`:

| Building block | What it does | Used by |
|---|---|---|
| `ExternalTransform` | read a chunk, compute, write chunks | `map`, second pass of `scan` |
| `RemoveWorker` | each worker folds the chunks it receives; no writes | `reduce`, first pass of `scan`, `find_if`, `histogram_by_index`, `materialize` |
| `DensePackStream` | each chunk yields any number of elements, packed into full chunks | `filter`, `flat_map` |
| `DensePack` | the same, in batches, for input that is generated or read by the caller | `flat_tabulate`, `pack` |

`scan` takes two passes: the first sums each chunk, and the second scans each
chunk starting from the total of those before it.

`partition` has its own loop. Each worker fills a private buffer per bucket,
because sharing buffers between workers made them wait on each other's locks.

## Delayed primitives

A delayed sequence is a tree of small objects describing a computation: `delay`
and `tabulate` are leaves, and `map`, `zip` and `scan` are inner nodes. Each node
has two main operations for logical chunk `i`:

- `plan(i, planner)` lists the chunks it needs from disk. A chunk needed in
  several places is read only once.
- `build(i, resolver)` returns an iterator that computes the elements. It must
  visit its children in the same order as `plan`.

`for_each_chunk` runs a tree in one pass, handing each chunk to a worker as soon
as its reads are done. `reduce` and `force` use it. `scan` uses it to compute the
starting value of every chunk, and then returns a new delayed sequence. Everything
is a template, so the compiler can inline the whole chain.

A delayed sequence points to its source `chunk_seq`s, which must outlive it.

## Sorting

`sample_sort` picks pivots from a random sample, scatters the input into buckets
of about 128 MB with `group_by_index`, sorts each bucket in memory, and
concatenates the buckets. `random_shuffle` has the same structure, with random
buckets.

`process_inplace` is the second half of both. Each worker reads one bucket,
processes another and writes back a third at the same time. That puts up to three
buckets per worker in memory, so `process_inplace_budgeted` handles the buckets in
groups that fit a memory budget (`PROCESS_INPLACE_BUDGET_BYTES`, by default a
quarter of available memory).

## Things to know

- Buffer pools used while scattering belong to Parlay's workers. Code that touches
  `bucket_allocator` must run on a Parlay worker, not a plain `std::thread`.
- `SYSCALL` logs a failure and continues. Use `CHECK` where continuing would
  corrupt data.
- Upstream ParlayLib examples define global names without include guards. Include
  at most one per `.cpp` file unless you have checked that they coexist.
- `make deps` patches bugs in the ParlayLib code it fetches. The Makefile explains
  each one.
