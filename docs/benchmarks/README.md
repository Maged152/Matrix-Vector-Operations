# Benchmarks Overview

The benchmark suite measures GPU execution time against the serial CPU reference and verifies the GPU result. Source lives in `benchmarks/`.

```text
benchmarks/
├── CMakeLists.txt          add_benchmarks() helper + aggregate `benchmarks` target
├── common/bench_common.hpp Shared utilities: random data, timers, SNR/error checks, output
├── vector/
│   ├── add/                call.hpp + run.cpp + CMakeLists.txt
│   ├── sub/, mul/, div/
│   ├── add_scalar/, sub_scalar/, mul_scalar/, div_scalar/
│   ├── sum/, mean/
│   ├── conv/               12 executables (kernels 3, 13, 63, 64 x FULL/SAME/VALID)
│   └── activation/         9 executables (one per ActivationMode)
└── matrix/
    ├── dot/                2048 x 2048 matrix multiplication
    └── conv/               6 executables (kernels 3x3, 7x7 x FULL/SAME/VALID)
```

- [Vector benchmarks](vector.md)
- [Matrix benchmarks](matrix.md)

## Target naming and case selection

Each benchmark directory defines one `run.cpp` shared by all cases in that directory and a `call.hpp` containing a case struct plus one or more `inline constexpr` case objects. For example `benchmarks/vector/add/call.hpp` defines `bench::AddCase` and `bench::add`.

The directory `CMakeLists.txt` calls:

```cmake
add_benchmarks(bench_vector
    add
)
```

For each `case_name`, `benchmarks/CMakeLists.txt` defines a target named `<prefix>_<case_name>` (for example `bench_vector_add` or `bench_matrix_conv_full_3`), compiles the directory's `run.cpp`, sets the compile definition `BENCH_CASE=<case_name>`, links `MVOp` and `reference`, and adds `benchmarks/` and `benchmarks/common/` to include paths.

The compile definition is what makes `bench::BENCH_CASE` in `run.cpp` work: the preprocessor expands `BENCH_CASE` to the selected case identifier, so `bench::BENCH_CASE` becomes `bench::add` for target `bench_vector_add`. Each case struct must therefore match the structured binding in that directory's `run.cpp`.

The aggregate custom target `benchmarks` depends on every benchmark executable:

```powershell
cmake --build build/cuda_release --target benchmarks
```

Build one benchmark:

```powershell
cmake --build build/cuda_release --target bench_vector_add
```

## Execution model

Each benchmark executable:

1. Reads its compile-time case from `bench::BENCH_CASE` (command-line arguments are ignored).
2. Generates inputs deterministically with `bench::MakeRandom(count, min, max)` using `std::mt19937` seed `0x5EED1234` (fixed seed, unlike `RandomInit`).
3. Copies data into CPU reference and `MemType::GPU` storage (`qlm::Vector<GPU>`, `qlm::Matrix<GPU>`, `qlm::Array<1, GPU>`).
4. Runs the CPU reference once inside `qlm::Timer<qlm::usec>` (`reference_timer`).
5. Creates a CUDA stream, performs one warm-up GPU call, synchronizes, then times one GPU call + `cudaStreamSynchronize(stream)` inside `timer`. Data preparation/copies and warm-up are outside the timed region.
6. Downloads the GPU result (synchronously) and verifies it against the CPU reference.
7. Prints a result record and returns `0` for PASS or `1` for FAIL.

Timings are printed in milliseconds (microsecond timer values divided by 1000 with 3 decimals). `Speedup = CPU time / GPU time`, formatted with 3 significant digits, or `N/A` for non-finite/invalid timings.

## Verification metrics

`benchmarks/common/bench_common.hpp`:

| Metric | Used by | Rule |
| --- | --- | --- |
| SNR check (`VerifySNR`) | Vector/matrix output benchmarks | Computes `SNR_dB = 10 * log10(signal_energy / noise_energy)`. Requires `SNR_dB >= 100.0 dB`. Zero noise is infinite SNR/pass; zero signal with nonzero noise fails; non-finite values fail. For vectors, downloads all elements with `cudaMemcpyDeviceToHost`; for matrices, downloads rows using `Matrix::Stride()`. |
| Scalar reduction check (`VerifyScalarReduction`) | `sum`, `mean` | Downloads one float and checks `|actual - reference| <= 1e-4 * max(1.0, |reference|)`. Non-finite values fail. |

## Output format

Each executable prints fields in aligned `key : value` style. Example vector/matrix record:

```text
=== Add [vector] ===
Status     : PASS
Size       : 10000000
Param      : -
CPU time   : 12.345 ms
GPU time   : 1.234 ms
Speedup    : 10.0x
SNR        : 132.5 dB
```

Scalar reductions replace the `SNR` line with `CPU result`, `GPU result`, and `Max error` (the absolute error). `Status` is `PASS` or `FAIL`; the process exit code mirrors it. `Param` is `-` when empty.

## Building and running

Benchmarks are **not registered with CTest**; run executables directly. Typical locations on a single-config generator (such as Ninja/Makefiles) are:

```text
build/cuda_release/benchmarks/vector/add/bench_vector_add[.exe]
build/cuda_release/benchmarks/matrix/dot/bench_matrix_dot[.exe]
build/cuda_release/benchmarks/vector/conv/bench_vector_conv_full_3[.exe]
build/cuda_release/benchmarks/matrix/conv/bench_matrix_conv_same_7[.exe]
```

With multi-config generators (Visual Studio), executables are placed under a configuration subdirectory such as `Release/` before the binary name. Use the exact paths generated by your build tree if in doubt.

Benchmarks link the `reference` target from `tests/reference`, so configure with `MVOp_BUILD_TESTING=ON` (default) when `MVOp_BUILD_BENCHMARKS=ON`. Disable benchmarks for faster library-only rebuilds with `-DMVOp_BUILD_BENCHMARKS=OFF`.

## Adding a benchmark case

1. Add a case struct and `inline constexpr` case object(s) to the directory's `call.hpp`, or create a new directory under `benchmarks/vector/` or `benchmarks/matrix/` with its own `call.hpp`, `run.cpp`, and `CMakeLists.txt`.
2. Extend `add_benchmarks(bench_vector ...)` / `add_benchmarks(bench_matrix ...)` in that directory's `CMakeLists.txt` with new case identifiers; CMake creates one target per identifier and sets `BENCH_CASE=<identifier>`.
3. Use `bench::BENCH_CASE` (structured bindings must match the case struct field order/types) and `bench::MakeRandom`, `bench::PrintVectorResult`/`PrintMatrixResult`/`PrintScalarResult`, and the `Verify*` helpers.
4. Re-run CMake configure; new group directories with a `CMakeLists.txt` are discovered automatically by the group glob (`CONFIGURE_DEPENDS`), while new case identifiers in existing `CMakeLists.txt` take effect on configure/build target regeneration.
5. Build with `--target benchmarks` (or the individual target) and run the executable; ensure it exits 0.
