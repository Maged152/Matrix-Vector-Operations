# Development

## Layout

- `tests/unit_tests`: GoogleTest unit tests. Each `source/vector/Test_*.cpp` or `source/matrix/Test_*.cpp` file becomes one test executable; include `test_helper.hpp` for comparison and timing helpers.
- `tests/reference`: CPU reference implementations in namespace `test` (`test::MatrixCPU`, `test::MatrixUM`, `test::VectorCPU`, `test::VectorUM`), linked by unit tests and benchmarks.
- `benchmarks`: benchmark cases and `run_benchmarks.py`. Benchmark directories under `benchmarks/vector/` and `benchmarks/matrix/` define `call.hpp` case data, `run.cpp`, and `CMakeLists.txt` calling `add_benchmarks(...)`.
- `lib/include` and `lib/source`: public headers and CUDA/C++ implementation.
- `docs`: this documentation.

Run tests and benchmarks as described in [Build and Run](build-and-run.md).

## Adding an operation

1. Declare the public function in the relevant header under `lib/include` (and include that header from `matrix_vector_op.hpp` if it belongs in the umbrella header). Order parameters as inputs (vectors/matrices), outputs (vectors/matrices), control parameters (for example `Norm_t`), then `cudaStream_t stream` last.
2. Implement the kernel and host wrapper in `lib/source/...`, and explicitly instantiate the template for `MemType::GPU` and `MemType::UM` (the supported operation memory types).
3. Add the CPU reference declaration and implementation under `tests/reference` (explicitly instantiate `CPU` and `UM` for vector templates).
4. Add a unit test under `tests/unit_tests/source/vector/` or `matrix/` using `test_helper.hpp`. Re-run CMake configure after adding files, because the test and reference source lists use globs without `CONFIGURE_DEPENDS`.
5. Add a benchmark case under `benchmarks/vector/` or `matrix/` following an existing directory's `call.hpp`, `run.cpp`, and `CMakeLists.txt`.
6. Add a function page under `docs/functions/` using the existing `API` / `Parameters` / `Example` / `Notes` structure, state at a glance that only `GPU` and `UM` are supported (link [Types and Memory](types-and-memory.md)), and link it from [docs/README.md](README.md). Remove the function from the planned list there when it becomes implemented.
