# Build and Run

This page covers configuring, building, testing, benchmarking, and installing MVOp.

## Requirements

| Requirement | Notes |
| --- | --- |
| NVIDIA CUDA-capable GPU | All MVOp operations execute on the GPU. |
| CUDA Toolkit | Tested with CUDA 11+. `nvcc` is used as the CUDA compiler in the presets. |
| CMake | 3.18 or newer for the library; 3.22 or newer for the default build that includes the test suite (`tests/unit_tests` and `tests/reference` declare 3.22). |
| C++20 compiler | MSVC, GCC, or Clang with CUDA support. |
| Internet access (first configure) | `cmake/FetchDependencies.cmake` fetches [ThreadPool v1.1.0](https://github.com/Maged152/ThreadPool) and [GoogleTest v1.15.0](https://github.com/google/googletest) with `FetchContent`. |

`lib/CMakeLists.txt` enables separable CUDA compilation and sets `CUDA_ARCHITECTURES 86`. Release CUDA flags are `-O3 -lineinfo --use_fast_math`; debug CUDA flags are `-G -O0`.

## CMake options

The top-level `CMakeLists.txt` defines these options when MVOp is the top-level project:

| Option | Default | Effect |
| --- | --- | --- |
| `BUILD_TESTING` | `ON` (from `include(CTest)`) | Enables CTest/test registration when combined with `MVOp_BUILD_TESTING`. |
| `MVOp_BUILD_TESTING` | `ON` | Builds `tests/` (reference library + GoogleTest unit tests). |
| `MVOp_BUILD_EXAMPLES` | `ON` | Builds `examples/`. |
| `MVOp_BUILD_BENCHMARKS` | `ON` | Builds `benchmarks/`. |

> Benchmarks link against the `reference` target defined in `tests/reference`. Keep `MVOp_BUILD_TESTING=ON` when `MVOp_BUILD_BENCHMARKS=ON`.

Disable parts you do not need, for example:

```powershell
cmake -S . -B build/library-only -DMVOp_BUILD_TESTING=OFF -DMVOp_BUILD_EXAMPLES=OFF -DMVOp_BUILD_BENCHMARKS=OFF
```

## Configure

General form:

```powershell
cmake -S <source_dir> -B <build_dir>
```

List available presets:

```powershell
cmake --list-presets
```

Configure with a preset (`cuda_release` or `cuda_debug`):

```powershell
cmake --preset cuda_release
# or
cmake --preset cuda_debug
```

Preset build directories are `build/cuda_release` and `build/cuda_debug` (configured by `CMakePresets.json`).

## Build

Build the default targets:

```powershell
cmake --build build/cuda_release
```

Build using the preset build configuration:

```powershell
cmake --build --preset cuda_release
```

For multi-config generators (for example Visual Studio), pass `--config`:

```powershell
cmake --build build/cuda_release --config Release
```

### Useful build targets

| Target | Description |
| --- | --- |
| `MVOp` (alias `qlm::MVOp`) | Static CUDA library (all `.cpp` and `.cu` sources in `lib/source`). |
| `benchmarks` | Custom target that builds every benchmark executable. |
| `reference` | CPU reference static library used by tests and benchmarks. |
| `example0` | Example executable from `examples/example0.cpp`. |
| `Test_Vector_Add`, `Test_Matrix_Dot`, ... | One executable per `tests/unit_tests/source/**/Test_*.cpp` file. |

Build a single target, for example:

```powershell
cmake --build build/cuda_release --target benchmarks
cmake --build build/cuda_release --target Test_Vector_Add
```

## Run tests

Tests are registered with `gtest_discover_tests()`. Use CTest so the same command works with every generator:

```powershell
ctest --test-dir build/cuda_release -C Release
```

Omit `-C Release` for single-config generators such as Ninja or Makefiles.

Common commands:

```powershell
# List discovered tests
ctest --test-dir build/cuda_release -C Release -N

# Run a subset by regex (names come from GoogleTest suites/cases)
ctest --test-dir build/cuda_release -C Release -R VectorAdd

# Run one parameterized case family
ctest --test-dir build/cuda_release -C Release -R "VectorAdd/Test_VectorAdd"

# Verbose output
ctest --test-dir build/cuda_release -C Release -V
```

On single-config generators, `cmake --build <build_dir> --target test` is also available from CTest.

Each unit test executable can be run directly as well (path is generator-dependent; on single-config generators it is under `build/<preset>/tests/unit_tests/`):

```powershell
.\build\cuda_release\tests\unit_tests\Test_Vector_Add.exe
```

The unit test CMake file also creates per-executable convenience targets named `Test_<ExecutableName>` (for example `Test_Test_Vector_Add`).

See [tests/README.md](tests/README.md) for test details.

## Run examples

The example target is named after its source file (`examples/example0.cpp` -> `example0`):

```powershell
cmake --build build/cuda_release --target example0
.\build\cuda_release\examples\example0.exe
```

The examples CMake file also defines a custom target `Example_example0` that runs it.

## Run benchmarks

Build all benchmark targets:

```powershell
cmake --build build/cuda_release --target benchmarks
```

Benchmark executables are not registered with CTest. Run them directly. Typical locations on a single-config build are `build/<preset>/benchmarks/vector/<case_dir>/bench_vector_<case>.exe` and `build/<preset>/benchmarks/matrix/<case_dir>/bench_matrix_<case>.exe`; with a multi-config generator, append the config directory before the executable name.

Examples:

```powershell
.\build\cuda_release\benchmarks\vector\add\bench_vector_add.exe
.\build\cuda_release\benchmarks\matrix\dot\bench_matrix_dot.exe
```

Each benchmark prints PASS/FAIL plus timings, CPU/GPU comparison, and SNR or error, and exits with code `0` on PASS and `1` on FAIL. See [benchmarks/README.md](benchmarks/README.md) for the full target list and case tables.

## Install

```powershell
cmake --install build/cuda_release --prefix <install_dir>
```

The install step installs:

- the static library `MVOp` under `lib/` (DLL under `dll/` on Windows),
- public headers (`*.hpp`) from `lib/include` and `lib/dependencies` under `include/`,
- CMake package files `MVOpConfig.cmake`, `MVOpConfigVersion.cmake`, and `MVOpTargets.cmake` under `cmake/`.

The exported CMake target is `qlm::MVOp` (namespace `qlm`):

```cmake
find_package(MVOp CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE qlm::MVOp)
```

## Clean rebuild tips

- Delete `build/` to force a clean configure; `FetchDependencies.cmake` re-downloads dependencies on configure when needed.
- If you reconfigure generated test/benchmark sources, CMake `GLOB` with `CONFIGURE_DEPENDS` (benchmarks) and globbing in tests/examples discover new files after reconfigure.
- Runtime CUDA errors can come from running the library on a GPU that does not match the compiled `sm_86` architecture or from stale streams; see [types-and-memory.md](library/types-and-memory.md) for stream/error behavior.
