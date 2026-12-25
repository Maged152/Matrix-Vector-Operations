# Benchmark Plan for Matrix-Vector-Operations

## Overview

Add a top-level `benchmarks/` suite that:

- Benchmarks vector and matrix operations against a plain CPU implementation.
- Uses `MemType::GPU` and CUDA events for GPU timing.
- Measures upload + compute + download for total time.
- Verifies every result against the CPU baseline before reporting it.
- Outputs machine-readable CSV rows.
- Includes a Python script to build/run all benchmarks and produce a final CSV with metadata.

This plan merges the existing benchmark proposal with the stream-aware API work already completed for vector functions.

---

## 1. Prerequisite Library Fixes

Three existing bugs must be fixed before benchmarking with `MemType::GPU`:

1. **`Sum` does not zero the result**
   - `VectorSum_Cuda` uses `atomicAdd(result, ...)` without initializing `result`.
   - `Mean` is affected because it calls `Sum`.
   - Fix: zero the result before the kernel, e.g. `cudaMemsetAsync(result.Data(), 0, sizeof(float), stream)`.

2. **`Sum` can read past the input**
   - `Vector_Sum.cu` reads `in[gid]` without checking `gid < length`.
   - Fix: guard the read, e.g.

   ```cpp
   const float first_element = (gid < length) ? in[gid] : 0.0f;
   partial_sum[tid] = first_element + second_element;
   ```

3. **`SAME` vector convolution with an even kernel can overrun shared memory**
   - `VectorConvSame_CudaSM` allocates `block_size + kernel_length - 1` elements.
   - For even kernels, `d = kernel_length`, so the upper halo write can access one element past the allocation.
   - Fix: allocate enough shared memory, e.g. `block_size + kernel_length` elements, or size using `2 * r` plus block size.

Recommended: add focused regression tests for:

- Repeated `Sum` calls do not accumulate.
- `Sum` on lengths such as `7` and `20000`.
- `SAME` vector convolution with an even kernel and `output_length % 256 == 0`.

---

## 2. Directory Layout

```text
benchmarks/
  CMakeLists.txt
  include/
    bench_common.hpp       # timing, seeded data, correctness, CLI, output
    cpu_baseline.hpp       # plain float*/double CPU loops
  source/
    bench_elementwise.cpp  # vector + scalar add/sub/mul/div
    bench_reduction.cpp    # sum, mean
    bench_activation.cpp   # all 9 activation modes
    bench_vector_conv.cpp  # full/same/valid modes
    bench_matrix_dot.cpp
    bench_matrix_conv.cpp
  run_benchmarks.py
```

- One executable per operation family.
- No dependency on `tests/reference` or gtest; benchmarks use their own CPU baseline.
- Grouped executables keep build and discovery simple.

---

## 3. CMake Integration

- Root `CMakeLists.txt`:

  ```cmake
  option(MVOp_BUILD_BENCHMARKS "Enable benchmarks" ON)
  ```

  Add:

  ```cmake
  if(MVOp_BUILD_BENCHMARKS)
      message(STATUS "Benchmarks for ${PROJECT_NAME} are enabled")
      add_subdirectory(benchmarks)
  endif()
  ```

- `benchmarks/CMakeLists.txt`:
  - Glob `source/*.cpp`.
  - Create one executable per source file, named after the file (`bench_elementwise`, etc.).
  - Link `${PARENT_PROJECT_NAME}` and `CUDA::cudart`.
  - Include `benchmarks/include`.
  - Set C++20.
  - Add a `benchmarks` custom target depending on all benchmark executables, so the Python script can build only benchmarks.

---

## 4. Benchmark Measurement Design

All benchmark compute uses `MemType::GPU` for vectors and `qlm::Matrix` for matrices. No `UM` benchmark mode in v1.

For each case:

1. Generate deterministic host inputs using a fixed-seed RNG (`std::mt19937`), not `RandomInit`.
2. Compute the CPU baseline with plain `float*`/`double` loops:
   - Single-threaded.
   - Cache-friendly loop order for matrix dot (`i-k-j`) and convolution.
   - `double` accumulator for `Sum`/`Mean`; `float` for the rest.
   - No `qlm::Vector::Get/Set` calls.
3. Upload inputs once to GPU.
4. Run the GPU operation once, download output, and verify correctness.
   - If incorrect: print `FAIL`, continue other cases, executable exits non-zero.
   - Check `cudaGetLastError()` after operations.
5. On passing cases, measure:
   - **`cpu_ms`**: median wall time of the CPU baseline (`std::chrono::steady_clock`).
   - **`gpu_ms`**: median CUDA event time around the GPU call with inputs already resident. Includes on-stream work such as conv kernel copies and kernel execution.
   - **`total_ms`**: median wall time of upload + GPU call + download using preallocated buffers, explicitly synchronizing the default stream before stopping the timer.
6. Warm-up and repeats:
   - Default warm-up: 3.
   - Up to 20 measured repeats.
   - Adaptive early stop for expensive cases based on a time budget (e.g. ~400–500 ms of CPU measurement), with at least 3 repeats.
   - Allow `--repeats` and `--warmup` overrides.
   - Record actual repeats in CSV.
7. Speed-ups:
   - `speedup = cpu_ms / gpu_ms`
   - `speedup_total = cpu_ms / total_ms`
   - Use `N/A` if denominator is effectively zero.

Use default stream (`stream = 0`) for all calls. Custom-stream benchmark coverage can be added later.

---

## 5. Correctness Checks and Input Ranges

Use deterministic seeded inputs.

| Operation | Inputs | Check |
|---|---|---|
| Add, Sub, Mul (vector/scalar) | `[-10, 10)`, scalar e.g. `2.0f` | Exact match |
| Div (vector/scalar) | Denominator `[1, 10)`, scalar `2.0f` | Absolute + relative tolerance, e.g. `atol=1e-6`, `rtol=1e-5` |
| Activations | `[-10, 10)` | `atol=1e-6`, `rtol=1e-5` |
| Sum, Mean | `[0, 1)` | Compare against double accumulator: `abs(gpu - ref) <= 1e-4 * max(1, abs(ref))` |
| Vector conv, Matrix conv | Inputs and kernels `[0, 1)` | SNR >= 100 dB |
| Matrix dot | `[0, 1)` | SNR >= 100 dB |

Positive inputs for reductions, convolution, and matrix dot avoid cancellation making SNR or relative error meaningless.

Record `max_error` or measured SNR in the CSV so thresholds can be tuned after the first run.

---

## 6. Benchmark Cases

| Benchmark | Cases |
|---|---|
| Vector elementwise | Lengths `7, 20000, 1000, 100000, 1000000, 10000000`; Add, Sub, Mul, Div vector and scalar variants |
| Sum, Mean | Same lengths as above |
| Activation | Lengths `1000, 100000, 1000000, 10000000`; all 9 activation modes |
| Vector conv | Input lengths `65536, 100000`; kernels `3, 13, 63, 64`; modes `FULL`, `SAME`, `VALID` |
| Matrix dot | Square sizes `128, 512, 1024, 2048` |
| Matrix conv | `512x512` and `1080x1920`; kernels `3x3` and `7x7`; modes `FULL`, `SAME`, `VALID` |

Notes:

- Length `65536` is a multiple of 256 and with kernel `64` exercises the shared-memory convolution path and the fixed even-kernel bug.
- Length `100000` exercises the non-shared-memory convolution path.

---

## 7. Benchmark Output Format

Default output: readable table per executable.

`--csv` output: one header row followed by one CSV row per case.

Proposed columns:

```csv
operation,variant,size,param,cpu_ms,gpu_ms,total_ms,speedup,speedup_total,status,max_error,repeats
```

Examples of `variant` and `param`:

- `Add`, `vector`, size `1000000`, param empty
- `Add`, `scalar`, size `1000000`, param `scalar=2`
- `Conv`, `SAME`, size `65536`, param `kernel=64`
- `Conv`, `matrix-SAME`, size `1080x1920`, param `kernel=7x7`
- `Activation`, `SIGMOID`, size `1000000`, param empty

`status` is `PASS` or `FAIL`.

---

## 8. Python Runner

`benchmarks/run_benchmarks.py` uses only the Python standard library.

Behavior:

1. Configure and build using the `cuda_release` preset:
   - `cmake --preset cuda_release`
   - `cmake --build build/cuda_release --config Release --target benchmarks`
   - Options: `--preset`, `--build-dir`, `--no-build`.
2. Discover `bench_*` executables under the build directory (`.exe` on Windows, no extension elsewhere).
3. Support `--filter` to run matching executables.
4. Run each executable with `--csv`, capture stdout/stderr, enforce a timeout.
5. Parse CSV rows.
6. Keep going if one executable crashes or times out, then report all failures at the end.
7. Add metadata columns:
   - `gpu_name` via `nvidia-smi` (empty if unavailable)
   - date
   - git commit
8. Write final CSV (default `benchmarks/results/results.csv`, overridable with `--output`), creating directories as needed.
9. Exit non-zero if any executable crashed or any row is `FAIL`.

Also expose `--repeats`, `--warmup`, and useful pass-through benchmark arguments.

---

## 9. Order of Work

1. Fix the three library bugs and add targeted regression tests.
2. Implement `bench_common.hpp`, `cpu_baseline.hpp`, CMake integration, and `bench_elementwise.cpp` with `Add` only.
3. Build and run manually; verify numbers, correctness gate, and CSV output.
4. Add `run_benchmarks.py` and validate the full pipeline on the single benchmark executable.
5. Add remaining vector benchmarks:
   - vector/scalar elementwise operations
   - reductions
   - activation
   - vector convolution
6. Add matrix dot and matrix convolution benchmarks.
7. Run the full suite, inspect CSV output, and tune tolerances or repeat budgets if needed.

---

## 10. Questions to Confirm Before Implementation

1. **Bug fixes and tests:** OK to fix the three library bugs as part of this work and add small regression unit tests for them?
2. **GPU memory only:** Is `MemType::GPU`-only benchmarking acceptable for v1, with `UM` left out?
3. **Input distributions:** OK to use positive `[0, 1)` inputs for Sum/Mean/Conv/Matrix Dot to keep SNR and tolerances stable, or should they use `[-1, 1)` like the unit tests?
4. **Matrix timing:** Include matrix dot and matrix conv in the first full pass, or after all vector benchmarks are working?
