// Shortest paths over a graph whose edges are stored on the SSDs.
//
//   usage: bellman_fordExample [n] [avg_degree]
//
// Runs both versions in chunk_bellman_ford.h on a random (RMAT) graph: the
// direct translation of Parlay's algorithm, and the one built on
// segmented_reduce.  The first does a separate read for every vertex in every
// round, so it is skipped on all but tiny graphs.

// clang-format off
// graph_utils.h must come before parlaylib's bellman_ford.h.
#include <iostream>
#include <optional>

#include "ChunkSequence/helper/graph_utils/graph_utils.h"
#include "parlaylib-examples/bellman_ford.h"
#include "ChunkSequence/examples/chunk_bellman_ford.h"
#include "ChunkSequence/examples/example_utils.h"
#include "ChunkSequence/helper/graph_utils/external_rmat.h"
// clang-format on

// Edge lists larger than this take too long one vertex at a time.
static constexpr size_t kPerVertexMaxBytes = 512 * 1024;

using distances = parlay::sequence<long double>;

// Unreachable vertices hold a huge value; real distances are far below this.
static bool reachable(long double d) { return d < 1e15L; }

static bool same_distances(const distances& a, const distances& b) {
  if (a.size() != b.size()) return false;
  for (size_t v = 0; v < a.size(); v++) {
    if (reachable(a[v]) != reachable(b[v])) return false;
    if (reachable(a[v]) && a[v] != b[v]) return false;
  }
  return true;
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  const size_t n_requested = size_arg(argc, argv, 200);
  const size_t m_requested =
      n_requested * ((argc > 2) ? std::stoull(argv[2]) : 8);
  const size_t start = 0;

  // The edges go straight to the drives; only the per-vertex offsets
  // (graph.degree_scan) are held in DRAM.  The graph is symmetric, so it is its
  // own transpose, which is what the algorithm needs.
  chunk_csr graph = ExternalGraphUtils::external_rmat_symmetric_graph(
      n_requested, m_requested, "bf_edges", /*minw=*/1.0L, /*maxw=*/20.0L);
  const size_t n = graph.degree_scan.size() - 1;
  const size_t m = graph.degree_scan[n];
  std::cout << n << " vertices, " << m << " edges\n";

  size_t rounds = 0;
  distances fast = external_bellman_ford_fast(graph, start, &rounds);
  std::cout << parlay::count_if(fast, reachable) << " reachable vertices, "
            << rounds << " rounds\n";

  bool ok = true;
  if (m * sizeof(weighted_edge) <= kPerVertexMaxBytes)
    ok &=
        report_check("the per-vertex version",
                     same_distances(fast, external_bellman_ford(graph, start)));
  else
    std::cout << "too many edges to run the per-vertex version\n";

  if (can_check_in_memory(48 * n + 64 * m_requested)) {
    // Both generators are deterministic, so this is the same graph.
    using utils = graph_utils<size_t>;
    auto graph_mem = utils::add_weights<long double>(
        utils::rmat_symmetric_graph((long)n_requested, (long)m_requested), 1.0L,
        20.0L);
    std::optional<distances> expected =
        bellman_ford<long double>(start, graph_mem);
    ok &= report_check("parlay bellman_ford",
                       expected && same_distances(fast, *expected));
  }

  remove_drive_files({"bf_edges"});
  return ok ? 0 : 1;
}
