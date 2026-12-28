# Vector Benchmarks

Vector benchmark sources live in `benchmarks/vector/`. All vector executables use `qlm::Vector<qlm::MemType::GPU>` for GPU inputs/outputs and `qlm::Vector<qlm::MemType::CPU>` for the reference baseline; scalar inputs/results use `qlm::Array<1, qlm::MemType::GPU>`.

## Elementwise benchmarks

| Executable | Variant | Length | Input data | Operation | Check |
| --- | --- | --- | --- | --- | --- |
| `bench_vector_add` | `vector` | 10,000,000 | `a`, `b` uniform `[-10, 10]` | `qlm::Add<GPU>` vs `test::Add<CPU>` | SNR >= 100 dB |
| `bench_vector_sub` | `vector` | 10,000,000 | `a`, `b` uniform `[-10, 10]` | `qlm::Sub<GPU>` vs `test::Sub<CPU>` | SNR >= 100 dB |
| `bench_vector_mul` | `vector` | 10,000,000 | `a`, `b` uniform `[-10, 10]` | `qlm::Mul<GPU>` vs `test::Mul<CPU>` | SNR >= 100 dB |
| `bench_vector_div` | `vector` | 10,000,000 | `a` uniform `[-10, 10]`, `b` uniform `[1, 10]` | `qlm::Div<GPU>` vs `test::Div<CPU>` | SNR >= 100 dB |

## Scalar benchmarks

| Executable | Variant | Param | Length | Input data | Scalar | Operation | Check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bench_vector_add_scalar` | `scalar` | `scalar=2` | 10,000,000 | uniform `[-10, 10]` | `2.0f` in `Array<1, GPU>` | `qlm::Add<GPU>(vec, array, dst)` vs `test::Add<CPU>(vec, 2.0f, dst)` | SNR >= 100 dB |
| `bench_vector_sub_scalar` | `scalar` | `scalar=2` | 10,000,000 | uniform `[-10, 10]` | `2.0f` | `Sub` | SNR >= 100 dB |
| `bench_vector_mul_scalar` | `scalar` | `scalar=2` | 10,000,000 | uniform `[-10, 10]` | `2.0f` | `Mul` | SNR >= 100 dB |
| `bench_vector_div_scalar` | `scalar` | `scalar=2` | 10,000,000 | uniform `[-10, 10]` | `2.0f` | `Div` | SNR >= 100 dB |

Each scalar benchmark creates `GpuElement scalar_gpu; scalar_gpu.Set(0, scalar_value);`, runs one warm-up call, synchronizes, then times a second call and synchronizes.

## Reduction benchmarks

| Executable | Variant | Length | Input data | Reference | GPU | Check |
| --- | --- | --- | --- | --- | --- | --- |
| `bench_vector_sum` | `vector` | 10,000,000 | uniform `[0, 1]` | `test::Sum<CPU>` | `qlm::Sum<GPU>` | `VerifyScalarReduction`: abs error <= `1e-4 * max(1, |ref|)` |
| `bench_vector_mean` | `vector` | 10,000,000 | uniform `[0, 1]` | `test::Mean<CPU>` | `qlm::Mean<GPU>` | `VerifyScalarReduction` |

`Sum` accumulates into its result buffer, so `bench_vector_sum` calls the warm-up, synchronizes, zeroes `result_gpu` with `qlm::SetMemory(..., 0.0f, MemType::GPU, 0)`, then times the second call. `Mean` zeroes its own output internally, so `bench_vector_mean` simply warms up and times another call.

Their output uses the scalar reduction format (`CPU result`, `GPU result`, `Max error`) via `bench::PrintScalarResult`.

## Vector convolution benchmarks

Input length 100,000; input and kernel are uniform `[0, 1]`; output is allocated to the mode-specific length (`FULL`: `n + m - 1`, `SAME`: `n`, `VALID`: `max(0, n - m + 1)`); compared with SNR >= 100 dB. Variant is the mode name and `Param` is `kernel=<m>`.

| Kernel length | `FULL` executable | `SAME` executable | `VALID` executable |
| --- | --- | --- | --- |
| 3 | `bench_vector_conv_full_3` | `bench_vector_conv_same_3` | `bench_vector_conv_valid_3` |
| 13 | `bench_vector_conv_full_13` | `bench_vector_conv_same_13` | `bench_vector_conv_valid_13` |
| 63 | `bench_vector_conv_full_63` | `bench_vector_conv_same_63` | `bench_vector_conv_valid_63` |
| 64 | `bench_vector_conv_full_64` | `bench_vector_conv_same_64` | `bench_vector_conv_valid_64` |

All vector convolution cases reference `test::Conv<CPU>` and call `qlm::Conv<GPU>` on a created stream. Note that `Conv` copies the kernel to constant memory on the host before each launch (included in the timed GPU call region).

## Activation benchmarks

Input length 10,000,000, uniform `[-10, 10]`; output is compared against `test::Activation<CPU>` with SNR >= 100 dB. `Variant` prints the mode name; `Param` is `-`.

| Executable | Mode |
| --- | --- |
| `bench_vector_activation_step` | `qlm::ActivationMode::STEP` |
| `bench_vector_activation_linear` | `LINEAR` |
| `bench_vector_activation_sigmoid` | `SIGMOID` |
| `bench_vector_activation_relu` | `RELU` |
| `bench_vector_activation_tanh` | `TANH` |
| `bench_vector_activation_leaky_relu` | `LEAKY_RELU` |
| `bench_vector_activation_swish` | `SWISH` |
| `bench_vector_activation_elu` | `ELU` |
| `bench_vector_activation_gelu` | `GELU` |

Vector benchmark total: 31 executables.

## Running

```powershell
cmake --build build/cuda_release --target benchmarks

.\build\cuda_release\benchmarks\vector\add\bench_vector_add.exe
.\build\cuda_release\benchmarks\vector\sum\bench_vector_sum.exe
.\build\cuda_release\benchmarks\vector\conv\bench_vector_conv_same_64.exe
.\build\cuda_release\benchmarks\vector\activation\bench_vector_activation_gelu.exe
```

See [README.md](README.md) for target naming, output fields, verification rules, and multi-config build paths.
