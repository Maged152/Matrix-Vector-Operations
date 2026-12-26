---
name: Running and Debugging MVOp Tests
description: Use when building, running, filtering, or debugging MVOp vector unit tests, especially when tests fail with CUDA errors, SEH 0xC0000006, or numeric mismatches.
---

# Running and Debugging MVOp Tests

## Build and run

Run these from the repository root in PowerShell.

### Reconfigure CMake

Only needed after adding or removing source files (CMake globs sources):

```powershell
cmake --preset cuda_release
```

### Build

The project uses the Visual Studio generator, so `--config Release` is required and binaries live under `Release/`:

```powershell
cmake --build build/cuda_release --config Release --target MVOp Test_Vector_Add
```

### Run a full test executable

```powershell
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_Add.exe --gtest_brief=1
```

### Run a specific test case

List exact test names first:

```powershell
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_Add.exe --gtest_list_tests
```

Filter by suite/test name or parameter index:

```powershell
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_Add.exe --gtest_filter="Test_VectorAdd/VectorAdd.Test_VectorAdd/0"
```

Useful filter forms:

```powershell
# All parameters of one parameterized suite
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_Add.exe --gtest_filter="*Test_VectorAdd*"

# Exclude one parameter
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_Add.exe --gtest_filter="*Test_VectorAdd*:-*Test_VectorAdd/23"

# Repeat to catch intermittent failures
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_Div.exe --gtest_filter="*Test_VectorDiv*" --gtest_repeat=3
```

### Run via CTest

```powershell
ctest --test-dir build/cuda_release -C Release --output-on-failure
ctest --test-dir build/cuda_release -C Release -R "Test_Vector_Add" --output-on-failure
```

When changing anything under `lib/`, rebuild `MVOp` or the test target so the executable relinks against the updated library.

## Triage checklist

1. **Reproduce in isolation.** Run the single failing test with `--gtest_filter`. If it passes alone, suspect state left by earlier tests, a sticky CUDA error, or value-dependent failures (`RandomInit` uses `random_device`).

2. **Find the first CUDA error.**
   - `invalid device ordinal` or a failed `cudaMemPrefetchAsync` can leave a sticky CUDA error; `PrefetchToGPU()` clears unsupported prefetch errors as a hint.
   - SEH `0xC0000006` is Windows `STATUS_IN_PAGE_ERROR`. In this project it often appeared as a secondary fault after an earlier CUDA/unified-memory error, not as the root cause. Check output for the first CUDA error before the crash.
   - Verify kernel launch errors are checked where relevant (for example `SetMemory` checks its launch error; `Conv` checks `cudaMemcpyToSymbol`).

3. **Check async/unified-memory races.**
   - Confirm the test passes its stream to the `qlm::` call and calls `cudaStreamSynchronize(stream)` before comparing results or calling `timer_gpu.End()`.
   - Confirm `Sum` result is initialized with `qlm::SetMemory(..., 0.0f, mem_type, stream)` because `Sum` accumulates.
   - See the `cuda-stream-operations` skill for the full stream contract.

4. **Investigate numeric mismatches.**
   - Tests using `threshold = 0.0f` require exact equality with the CPU reference.
   - With `--use_fast_math`, device `/` is approximate; `OpDiv` uses `__fdiv_rn(a, b)` for IEEE round-to-nearest results matching the CPU. Use explicit round-to-nearest intrinsics or SNR/tolerance comparisons for new approximate operations.
   - For `Div` tests, keep value ranges positive and ensure every min value is less than every max value in `::testing::Combine`.
   - Intermittent failures may depend on random values because `RandomInit` uses `std::random_device`.

5. **Diagnose GPU memory faults.**
   - Run the failing test under `compute-sanitizer --tool memcheck`.
   - Check bounds guards for partial blocks (indices `>= length`) and verify the `MemType` passed to `SetMemory` matches the allocation.

## Verification

After fixes, build with `--config Release` and rerun all affected vector test executables with `--gtest_brief=1`. Confirm no `0xC0000006`, CUDA errors, or failed tests remain.

Do not run `git commit` or `git push` unless the user explicitly asks.
