// Fast Fourier transform of a sequence stored on the SSDs, with an explicit
// transpose between the two stages.
//
//   usage: fft_transposeExample [n]
//
// The algorithm is in chunk_fft.h.  Compared with fft.cpp this moves 1.5x the
// bytes, but every access is sequential.

#include <complex>
#include <iostream>
#include <vector>

#include "ChunkSequence/examples/chunk_fft.h"
#include "ChunkSequence/examples/example_utils.h"
#include "absl/log/check.h"
#include "parlay/primitives.h"
#include "parlaylib-examples/fast_fourier_transform.h"

using ChunkFFT::cd;

static cd input_at(size_t i) {
  const double inv = 1.0 / 18446744073709551616.0;  // 1 / 2^64
  return cd{parlay::hash64(2 * i) * inv - 0.5,
            parlay::hash64(2 * i + 1) * inv - 0.5};
}

int main(int argc, char* argv[]) {
  ParseGlobalArguments(argc, argv);
  // View the input as an A x B matrix; n is rounded down to a power of two.
  const ChunkFFT::Dims dims =
      ChunkFFT::choose_dims(size_arg(argc, argv, size_t(1) << 20));
  const size_t N = dims.N, A = dims.A, B = dims.B;
  CHECK(N >= (size_t(1) << 16)) << "n must be at least 2^16";
  CHECK(B <= ChunkFFT::EPC) << "N must be at most 2^36; use fftExample instead";

  // Stage 1 expects each column of the matrix to be contiguous on disk.
  chunk_seq input = plaid::tabulate<cd>(
      N, "fft_in", [A, B](size_t p) { return input_at((p % A) * B + p / A); });

  chunk_seq rows = ChunkFFT::stage1_rows(input, dims, "fft_s1");
  chunk_seq transposed = ChunkFFT::transpose_pass(rows, dims, "fft_t_");
  chunk_seq result = ChunkFFT::stage2t_cols(transposed, dims, "fft_t2_");
  std::cout << "transformed " << N << " = " << A << " x " << B << " points\n";

  bool ok = true;
  if (can_check_in_memory(5 * N * sizeof(cd))) {
    auto x = parlay::tabulate(N, input_at);
    auto in_mem = ChunkFFT::in_mem_place(x, dims);
    ChunkFFT::in_mem_transform(in_mem, dims);
    auto errs =
        ChunkFFT::spectrum_errs(result.to_vector<cd>(), in_mem, complex_fft(x),
                                dims, ChunkFFT::out_perm_transpose);
    const double tolerance = 1e-6 * (errs.max_ref > 0 ? errs.max_ref : 1.0);
    ok = report_check("parlay complex_fft",
                      errs.err_oc <= tolerance && errs.err_mem <= tolerance);
  }

  remove_drive_files({"fft_in", "fft_s1", "fft_t_", "fft_t2_"});
  return ok ? 0 : 1;
}
