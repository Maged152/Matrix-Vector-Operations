# Matrix Benchmarks

Matrix benchmark sources live in `benchmarks/matrix/`. Matrix benchmarks use `qlm::Matrix<qlm::MemType::GPU>` for GPU inputs/outputs and the tightly packed CPU reference `test::Matrix` for the baseline.

## Matrix multiplication benchmark

| Executable | Variant | Size | Input data | Reference | GPU | Check |
| --- | --- | --- | --- | --- | --- | --- |
| `bench_matrix_dot` | `matrix` | `2048 x 2048` (both operands, `Size` prints `2048x2048`) | uniform `[0, 1]` | `test::Dot` | `qlm::Dot<GPU>` | SNR >= 100 dB |

- Allocates two 2048x2048 input matrices and one 2048x2048 output matrix (`4,194,304` floats each) on CPU and GPU.
- Inputs are filled by copying the generated `std::vector<float>` into `test::Matrix::data` and calling `Matrix<GPU>::FromCPU(vec.data(), 2048, 2048)`.
- One warm-up `qlm::Dot` call on a created stream is synchronized before the timed call.
- Output is downloaded using `Matrix::Stride()` (here tightly packed) by `VerifySNR`.

## Matrix convolution benchmarks

Input shape 1080 x 1920 (2,073,600 pixels); input and kernel values are uniform `[0, 1]`; output is allocated to the mode-specific shape; compared with SNR >= 100 dB via `VerifySNR`.

Variant names include the matrix mode (`matrix-FULL`, `matrix-SAME`, `matrix-VALID`); `Size` prints `1080x1920`; `Param` prints `kernel=<kr>x<kc>`.

| Kernel | `FULL` executable | `SAME` executable | `VALID` executable |
| --- | --- | --- | --- |
| 3x3 | `bench_matrix_conv_full_3` | `bench_matrix_conv_same_3` | `bench_matrix_conv_valid_3` |
| 7x7 | `bench_matrix_conv_full_7` | `bench_matrix_conv_same_7` | `bench_matrix_conv_valid_7` |

Output shapes used by the benchmark's `output_shape` lambda:

- `FULL`: `(1080 + kr - 1) x (1920 + kc - 1)`
- `SAME`: `1080 x 1920`
- `VALID`: `(1080 - kr + 1) x (1920 - kc + 1)`

Each executable creates a GPU stream, warms up `qlm::Conv<GPU>`, synchronizes, times one `qlm::Conv<GPU>` call + synchronization, then verifies against `test::Conv` (CPU), which uses the kernel as-is (no flip) to match the GPU kernel. The host-side constant-memory copy inside `qlm::Conv` is included in the timed region.

Matrix benchmark total: 7 executables (1 dot + 6 conv).

## Running

```powershell
cmake --build build/cuda_release --target benchmarks

.\build\cuda_release\benchmarks\matrix\dot\bench_matrix_dot.exe
.\build\cuda_release\benchmarks\matrix\conv\bench_matrix_conv_full_3.exe
.\build\cuda_release\benchmarks\matrix\conv\bench_matrix_conv_valid_7.exe
```

See [README.md](README.md) for target naming, output fields, verification rules, and multi-config build paths.
