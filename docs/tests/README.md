# Tests Overview

MVOp has two test-related components under `tests/`:

```text
tests/
├── CMakeLists.txt
├── unit_tests/
│   ├── CMakeLists.txt
│   ├── include/
│   │   ├── test_helper.hpp      Comparison, timing, and parameter helpers
│   │   └── print_types.hpp      Stream operators for qlm enums
│   └── source/
│       ├── vector/              Test_Vector_*.cpp (one GoogleTest executable each)
│       └── matrix/              Test_Matrix_*.cpp (one GoogleTest executable each)
└── reference/
    ├── CMakeLists.txt
    ├── include/
    │   ├── reference.hpp        Umbrella header
    │   ├── ref_vector.hpp       CPU/UM vector reference API
    │   └── ref_matrix.hpp       CPU matrix reference API
    └── source/
        ├── vector/              ref_vector_*.cpp
        └── matrix/              ref_matrix*.cpp
```

- [Unit tests](unit-tests.md): GoogleTest parameterized suites comparing the GPU library against the CPU reference.
- [Reference implementation](reference.md): the `test::` CPU code and matrix helper used by both unit tests and benchmarks.

## Quick run

```powershell
cmake --preset cuda_release
cmake --build --preset cuda_release
ctest --test-dir build/cuda_release -C Release
```

List discovered tests with `ctest --test-dir build/cuda_release -C Release -N`; filter with `-R <regex>`; add `-V` for verbose output. See [build-and-run.md](../build-and-run.md) for all generator combinations and options.

## Test philosophy

Every unit test follows the same structure:

1. Generate deterministic/random inputs on host.
2. Run the CPU reference (`test::...`) to compute expected values.
3. Copy data into `qlm::Vector<qlm::MemType::UM>` / `qlm::Matrix<qlm::MemType::UM>` GPU-accessible storage.
4. Launch the `qlm::...` operation on a non-default `cudaStream_t` and synchronize.
5. Compare reference and GPU results with either exact tolerance (`TestCompare`) or signal-to-noise ratio (`TestCompare_SNR`).
6. Print CPU and GPU timings (test diagnostics only; benchmarks are in `docs/benchmarks/`).

Because all tests run in-process against one CUDA device, a failing CUDA context or unsupported `sm_86` binary causes subsequent tests to fail quickly. Run a single executable or CTest filter when investigating a failure.
