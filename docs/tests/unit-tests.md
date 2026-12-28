# Unit Tests

Source: `tests/unit_tests/`.

## Build wiring

`tests/unit_tests/CMakeLists.txt`:

- Requires CMake 3.22 and calls `FetchContent_MakeAvailable(googletest)` (GoogleTest v1.15.0 is declared in `cmake/FetchDependencies.cmake`).
- Uses `file(GLOB_RECURSE TEST_SOURCES source/*.cpp)` and creates **one executable per test source file**, named after the file stem (for example `source/vector/Test_Vector_Add.cpp` -> `Test_Vector_Add`).
- Links each executable with `MVOp`, `GTest::gtest_main`, `reference`, and `qlm::ThreadPool`; adds `tests/unit_tests/include` to include directories.
- Calls `gtest_discover_tests(${TEST_NAME})` so each GoogleTest case (including each parameterized instantiation) becomes a separate CTest entry.
- Defines a custom target `Test_${TEST_NAME}` (for example `Test_Test_Vector_Add`) that runs the test executable directly.

Adding a new `source/<group>/Test_*.cpp` file requires re-running CMake configure because the glob does not use `CONFIGURE_DEPENDS`. New test files are picked up automatically on configure and need no `CMakeLists.txt` edit.

Test executables link only with the main library target and reference static library. They are built when `MVOp_BUILD_TESTING=ON` and `BUILD_TESTING=ON` (both default ON).

## Helpers in `test_helper.hpp`

Header `tests/unit_tests/include/test_helper.hpp` provides namespace `test` utilities and includes `gtest/gtest.h`, `reference.hpp`, `thread_pool.hpp`, and `print_types.hpp`.

| Helper | Purpose |
| --- | --- |
| `test::PrintParameter(value, name)` | Prints `[Parameters] <name> = <value>` with ANSI colors. |
| `test::PrintTime(cpu_timer, gpu_timer)` | Prints CPU time, GPU time, and a percentage faster/slower comparison using `qlm::Timer<qlm::usec>`. |
| `test::TestCompare(a, b, threshold)` | Elementwise `|a - b| > threshold` check. Overloads: `test::Matrix` vs `qlm::Matrix<mem_type>` (copies destination via `ToCPU`), `qlm::Vector<UM>` vs `qlm::Vector<UM>`, and `float` vs `float`. Returns `true` on pass. |
| `test::TestCompare_SNR(ref, src, threshold_db)` | Computes `10 * log10(signal_energy / noise_energy)` and returns `true` if `snr_db >= threshold_db`; zero noise (`noise_energy == 0`) counts as infinite SNR/pass. Overloads for UM vectors, `Array<1, UM>` scalar, and `test::Matrix` vs `qlm::Matrix<mem_type>`. |
| `test::Float2Int(vec)` | Truncates each element of a UM vector to integer-valued float. |
| `print_types.hpp` stream operators | `operator<<` for `qlm::Norm_t`, `qlm::BroadCast`, `qlm::ConvMode`, and `qlm::ActivationMode`. |

## Parameterized test pattern

All current tests are `TEST_P` parameterized suites using `testing::TestWithParam<std::tuple<...>>` except the matrix stride test. Example (`Test_Vector_Add`):

```cpp
struct VectorAdd : ::testing::TestWithParam<std::tuple<int, float, float>> {};

TEST_P(VectorAdd, Test_VectorAdd)
{
    auto& [length, min_val, max_val] = GetParam();
    qlm::Vector<qlm::MemType::UM> src1{ length }, src2{ length };
    qlm::Vector<qlm::MemType::UM> dst_cpu{ length }, dst_gpu{ length };

    src1.RandomInit(min_val, max_val);
    src2.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    test::Add(src1, src2, dst_cpu);          // CPU reference
    qlm::Add(src1, src2, dst_gpu, stream);   // GPU library call
    cudaStreamSynchronize(stream);

    EXPECT_EQ(test::TestCompare(dst_cpu, dst_gpu, 0.0f), true);
    cudaStreamDestroy(stream);
}
```

The tests:
- Use `MemType::UM` for both reference and library storage so the CPU reference can read/write elements through `Get`/`Set` while the GPU operation writes the same allocation.
- Time both reference and GPU paths, calling `cudaStreamSynchronize(stream)` before stopping the GPU timer.
- Use randomized inputs (seeded by `std::random_device` in `RandomInit`) and bounds from the test parameter tuples.
- Run all tests through `gtest_main`.

## Coverage summary

| Executable | GoogleTest suite(s) | Operation under test | Check | Parameters / notes |
| --- | --- | --- | --- | --- |
| `Test_Vector_Add` | `VectorAdd` | `qlm::Add` vector + vector | `TestCompare`, threshold `0.0` | Lengths `7, 100, 5000, 20000, 200000, 2000000`; ranges `[0,1]`, `[0,100]`, `[-100,1]`, `[-100,100]`. |
| `Test_Vector_Sub` | `VectorSub` | `qlm::Sub` vector + vector | Exact (`0.0`) | Same lengths/ranges as Add. |
| `Test_Vector_Mul` | `VectorMul` | `qlm::Mul` vector + vector | Exact (`0.0`) | Same lengths/ranges as Add. |
| `Test_Vector_Div` | `VectorDiv` | `qlm::Div` vector / vector | Exact (`0.0`) | Same lengths; numerator `[1,10]`/`[11,100]`, denominator positive to avoid zero. |
| `Test_Vector_ScalarAdd` | `VectorScalarAdd` | `qlm::Add` vector + `Array<1>` | Exact (`0.0`) | Lengths and ranges as Add; scalar set in `Array<1, UM>`. |
| `Test_Vector_ScalarSub` | `VectorScalarSub` | `qlm::Sub` vector - `Array<1>` | Exact (`0.0`) | Same. |
| `Test_Vector_ScalarMul` | `VectorScalarMul` | `qlm::Mul` vector * `Array<1>` | Exact (`0.0`) | Same; scalar `5.0f`. |
| `Test_Vector_ScalarDiv` | `VectorScalarDiv` | `qlm::Div` vector / `Array<1>` | Exact (`0.0`) | Same; scalar denominator. |
| `Test_Vector_Sum` | `VectorSum` | `qlm::Sum` reduction | `TestCompare_SNR`, threshold `40 dB` | Lengths `7, 256, 5000, 20000, 200000, 2000000`; zero-initializes `Array<1, UM>` with `SetMemory` before `Sum`. |
| `Test_Vector_Mean` | `VectorMean` | `qlm::Mean` reduction | `TestCompare_SNR`, threshold `60 dB` | Same lengths/ranges as Add; zeroes result before `Mean`. |
| `Test_Vector_Conv` | `VectorConv` | `qlm::Conv` 1D | `TestCompare_SNR`, threshold `100 dB` | Input lengths `29, 55, 100, 256, 1024, 5000`; kernel lengths `3, 5, 13, 27`; all `ConvMode`s; random `[-1,1]`/`[0,10]`. |
| `Test_Vector_Activation` | `VectorActivation` | `qlm::Activation` | `TestCompare_SNR`, threshold `100 dB` | Lengths `7, 100, 5000, 20000, 200000, 2000000`; all 9 `ActivationMode`s; `min` in `{-10, -1, 0}`, `max` in `{1, 10}`. |
| `Test_Matrix_Dot` | `MatrixDot`, `MatrixDotStride` | `qlm::Dot` matrix multiply | Parameterized: SNR `100 dB`; stride test: `TestCompare` threshold `0.01` | Dimensions `d0,d1,d2` each from `7, 100, 512, 2000`; stride test `5x7 * 7x6` with strides `9, 10, 8`. |
| `Test_Matrix_Conv` | `MatrixConv` | `qlm::Conv` 2D | `TestCompare_SNR`, threshold `100 dB` | Source rows `16, 33, 100, 1080`; cols `16, 45, 480, 1920`; kernels `3x3`, `7x7`; all modes; values `[-1,1]`. |

Additional suites/files may exist if new `Test_*.cpp` files are added; run `ctest -N` for the current list.

## Running specific tests

Using CTest from the build directory:

```powershell
# List all discovered tests
ctest --test-dir build/cuda_release -C Release -N

# Run all tests whose discovered name matches a regex
ctest --test-dir build/cuda_release -C Release -R VectorAdd

# Run a single parameterized case family (exact filtering)
ctest --test-dir build/cuda_release -C Release -R "VectorAdd/Test_VectorAdd"

# Verbose output
ctest --test-dir build/cuda_release -C Release -R "MatrixConv" -V
```

Or run a test executable directly (it supports standard GoogleTest flags such as `--gtest_filter`):

```powershell
.\build\cuda_release\tests\unit_tests\Test_Vector_Add.exe --gtest_list_tests
.\build\cuda_release\tests\unit_tests\Test_Vector_Add.exe --gtest_filter="*Test_VectorAdd*"
```

## Adding a unit test

1. Add `tests/unit_tests/source/vector/Test_Vector_<Name>.cpp` (or `matrix/`).
2. Include `test_helper.hpp`, `matrix_vector_op.hpp`, and `reference.hpp`.
3. Define a `TEST_P`/`TEST` case following the pattern above and use `test::` helpers for comparison.
4. Add or extend the matching CPU reference function in `tests/reference` plus its declaration in `ref_vector.hpp`/`ref_matrix.hpp`.
5. Re-run CMake configure so the new source is globbed, then build and run the new executable/CTest entry.

Remember that the test CMake target also defines a custom target named `Test_<executable-name>`; use CTest for normal runs.
