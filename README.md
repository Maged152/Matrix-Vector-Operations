# MVOp

MVOp is a high-performance C++ library for **vector and matrix operations** that **requires CUDA**.  
All computations are performed on the GPU, leveraging CUDA for maximum performance on large-scale linear algebra tasks. The API is designed to be clean and easy to use for GPU-accelerated workflows.

---

## Features

- **Vector and Matrix Operations:** Efficient GPU implementations for addition, multiplication, convolution, activation functions, matrix multiplication, and more.
- **CUDA-Only:** All operations require a CUDA-capable GPU and NVIDIA CUDA Toolkit.
- **Memory Models:** `CPU`, `GPU`, `UM` (unified/managed), and `PINNED` storage for `Vector`, `Array`, and `Matrix`.
- **CMake Presets:** Easy configuration for CUDA release/debug builds.
- **Tests & Benchmarks:** GoogleTest unit tests with a CPU reference implementation and CPU-vs-GPU benchmarks.
- **Installable:** Standard CMake install targets for easy integration.

---

## Documentation

Full documentation lives in the [`docs/`](docs/README.md) folder:

```text
docs/
├── README.md                  Documentation map
├── build-and-run.md           Configure, build, test, benchmark, install
├── tests/
│   ├── README.md              Test overview
│   ├── unit-tests.md          GoogleTest suites, filters, coverage
│   └── reference.md           CPU reference implementation
├── benchmarks/
│   ├── README.md              Harness, metrics, and output format
│   ├── vector.md              Vector benchmark cases
│   └── matrix.md              Matrix benchmark cases
└── library/
    ├── README.md              API overview, headers, quick start
    ├── types-and-memory.md    Memory types, streams, errors, helpers
    ├── vector/
    │   ├── README.md          Vector and Array classes
    │   ├── generic.md         Add/Sub/Mul/Div, Sum, Mean
    │   ├── dsp.md             Vector Conv
    │   └── ai.md              Activation functions
    └── matrix/
        ├── README.md          Matrix class
        ├── generic.md         Matrix Dot
        └── image.md           Matrix Conv
```

Quick links: [Build & Run](docs/build-and-run.md) · [Library API](docs/library/README.md) · [Vector API](docs/library/vector/README.md) · [Matrix API](docs/library/matrix/README.md) · [Tests](docs/tests/README.md) · [Benchmarks](docs/benchmarks/README.md)

---

## Quick Start

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const int n = 1 << 20;
    qlm::Vector<qlm::MemType::GPU> a(n), b(n), c(n);
    a.RandomInit(-1.0f, 1.0f);
    b.RandomInit(0.0f, 1.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Add(a, b, c, stream);
    cudaStreamSynchronize(stream);

    cudaStreamDestroy(stream);
    return 0;
}
```

---

## Build & Targets

### Configure

    $ cmake -S <source_dir> -B <build_dir>

You can use `presets`:

    $ cmake -S <source_dir> --preset <preset_name>

To list the existing presets:

    $ cmake --list-presets

### Build

    $ cmake --build <build_dir>

Preset build directories are `build/cuda_release` and `build/cuda_debug`:

    $ cmake --preset cuda_release
    $ cmake --build --preset cuda_release

See [docs/build-and-run.md](docs/build-and-run.md) for targets, options (`MVOp_BUILD_TESTING`, `MVOp_BUILD_EXAMPLES`, `MVOp_BUILD_BENCHMARKS`), examples, and install commands.

---

## Run Tests

Tests are registered with CTest via `gtest_discover_tests()`. The command to run them depends on the CMake generator you configured with.

### For all generators (recommended)

Using `ctest` directly works regardless of the generator:

    $ ctest --test-dir <build_dir> -C <config>

Where `<config>` is `Release` or `Debug` (with Visual Studio multi-config generators). Example using the preset build directory:

    $ ctest --test-dir build/cuda_release -C Release

### For single-config generators (Makefiles, Ninja)

If you configured with a single-config generator, the `test` build target is available:

    $ cmake --build <build_dir> --target test

### List available tests

    $ ctest --test-dir <build_dir> -C Release -N

### Run all tests for one operation (e.g. VectorAdd)

    $ ctest --test-dir <build_dir> -C Release -R VectorAdd

### Run a specific test case family (regex match on test name)

    $ ctest --test-dir <build_dir> -C Release -R "VectorAdd/Test_VectorAdd"

> Note: `gtest_discover_tests()` makes each discovered GoogleTest case/parameterized instantiation a separate CTest entry. Use `ctest -N` to see the exact names in your build, then filter with `-R`.

### Run tests with verbose output

    $ ctest --test-dir <build_dir> -C Release -V

See [docs/tests/README.md](docs/tests/README.md) for test coverage and how to add tests.

---

## Run Benchmarks

Build all benchmark executables:

    $ cmake --build build/cuda_release --target benchmarks

Run an executable directly (benchmarks are not CTest tests):

    $ .\build\cuda_release\benchmarks\vector\add\bench_vector_add.exe
    $ .\build\cuda_release\benchmarks\matrix\dot\bench_matrix_dot.exe

See [docs/benchmarks/README.md](docs/benchmarks/README.md) for all targets, case parameters, and output format.

---

## Install

    $ cmake --install <build_dir> --prefix <install_dir>

---

## Requirements

- NVIDIA CUDA-capable GPU
- CUDA Toolkit (tested with CUDA 11+)
- CMake 3.18 or newer (3.22+ needed for the default build with tests)
- C++20 compiler (MSVC, GCC, or Clang with CUDA support)

---

## License

MIT License (or your chosen license)
