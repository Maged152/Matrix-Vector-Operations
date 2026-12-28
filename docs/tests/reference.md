# CPU Reference Implementation (`test::`)

Source: `tests/reference/`.

`reference` is a static C++ library built from `tests/reference` and linked by both unit tests and benchmarks. It provides straightforward CPU implementations of the tested operations in namespace `test`, plus a simple host `test::Matrix` class (`tests/reference` is independent of `qlm::Matrix`).

It is **test infrastructure**, not part of the installed MVOp library.

## Build details

`tests/reference/CMakeLists.txt`:

- CMake 3.22, C++20, languages `CXX` and `CUDA`.
- Creates static library `reference` from `file(GLOB_RECURSE source/*.cpp)`.
- Links `CUDA::cudart` publicly because the included `qlm` headers include `cuda_runtime.h`.
- Public include directories:
  - `${CMAKE_SOURCE_DIR}/lib/include` (for `qlm::Vector`/`qlm::Matrix` headers)
  - `tests/reference/include`

Reconfigure CMake after adding a new source file to `tests/reference/source`, since the glob does not use `CONFIGURE_DEPENDS`.

## Headers and types

```cpp
#include "reference.hpp"   // includes ref_matrix.hpp and ref_vector.hpp
```

- `test::VectorCPU` = `qlm::Vector<qlm::MemType::CPU>`
- `test::VectorUM` = `qlm::Vector<qlm::MemType::UM>`
- `test::Matrix`: tightly packed CPU `float` matrix with:
  - `float* data`, `int columns`, `int rows` (public fields)
  - `Matrix()`, `Matrix(int rows, int columns)`, copy constructor, destructor
  - `Set(r, c, value)` (ignores out-of-range), `Get(r, c)` (returns signaling NaN out-of-range)
  - `Columns()`, `Rows()`
  - `RandomInit(min, max)` uniform distribution
  - `LinearInit()` fills row-major values `0, 1, 2, ...`
  - `Print()` fixed formatting
  - No stride support: all row indexing uses `r * columns + c`.

## Implemented reference operations

Vector operations are templated on `qlm::MemType` and explicitly instantiated for `qlm::MemType::CPU` and `qlm::MemType::UM` (plus some scalar return variants). The reference reads/writes elements through `Get`/`Set`, so `UM` storage works from host code.

| Reference function | Source file | Behavior |
| --- | --- | --- |
| `test::Add`, `Sub`, `Mul`, `Div` | `source/vector/ref_vector_{add,sub,mul,div}.cpp` | Elementwise vector-vector (up to `min(len0, len1)`) and vector-scalar overloads with `const float& val`. C++ arithmetic; `Div` is plain float division. |
| `test::Sum(src, float& dst)` | `source/vector/ref_vector_sum.cpp` | `dst = 0`, then sequential sum over elements. |
| `test::Mean(src, float& dst)` | `source/vector/ref_vector_mean.cpp` | `dst = 0`, calls `Sum`, divides by `src.Length()`. |
| `test::Conv(input, kernel, output, mode)` | `source/vector/ref_vector_conv.cpp` | 1D convolution matching MVOp: kernel reversed (`kernel[kernel_len - 1 - j]`), zero-padded FULL/SAME; returns silently if `output.Length()` does not match expected mode length. |
| `test::Activation(input, output, mode)` | `source/vector/ref_vector_activation.cpp` | Applies all 9 activation formulas using `std::exp`/`std::tanh`. |
| `test::Dot(src0, src1, dst)` | `source/matrix/ref_matrix_dot.cpp` | Naive triple-loop matrix multiplication using `Get`/`Set`; assumes tightly packed matrices with matching inner dimensions. |
| `test::Matrix` methods | `source/matrix/ref_matrix.cpp` | Constructors, element access, `RandomInit`, `LinearInit`, `Print`. |
| `test::Conv(src, kernel, dst, mode)` (matrix) | `source/matrix/ref_matrix_conv.cpp` | 2D convolution matching MVOp: kernel applied as-is (no flip), zero padding for `FULL`/`SAME`, validates `dst` dimensions and throws `std::runtime_error` if wrong, throws `std::invalid_argument` for an unsupported mode (all three enum values are supported). |

### Declared but not defined

`ref_vector.hpp` also declares reference signatures for `Cov`, `Corr`, `Dot`, `Angle`, `Mag`, `Unit`, `Var`, `Min`, `Max`, `MinMax`, `Norm`, `ArgMin`, `ArgMax`, `ArgMinMax`, and `WeightedSum`; `ref_matrix.hpp` declares `Add`, `Sub`, `Mul`, `Div`, `Transpose`, and matrix-scalar overloads. None of these have definitions in `tests/reference/source`, so calling them from tests/benchmarks will fail to link. They exist as future API scaffolding matching the library headers.

## Accuracy and timing notes

- Reference code is plain C++ (no multithreading or vectorization), so benchmark CPU timings measure a simple serial baseline; they are useful for relative speedup but not peak CPU performance.
- Reference reduction order is sequential; GPU `Sum` uses atomic block partial sums, so comparisons tolerate floating-point reassociation via SNR thresholds (40 dB for sum tests, 60 dB for mean tests) instead of exact equality.
- Unit tests instantiate UM/CPU types and call `ToCPU` where needed (for `qlm::Matrix` results) before comparison; see [unit-tests.md](unit-tests.md).
- Benchmarks call `test::` on `CpuVector()` / `test::Matrix` storage for the CPU baseline, while the GPU path uses `qlm::Vector<GPU>` / `qlm::Matrix<GPU>`; see [benchmarks/README.md](../benchmarks/README.md).

## Extending the reference library

1. Add/declare the reference function in `tests/reference/include/ref_vector.hpp` or `ref_matrix.hpp`.
2. Implement it in a `.cpp` file under `tests/reference/source/vector` or `source/matrix`.
3. For vector template functions, add explicit instantiations for `qlm::MemType::CPU` and `qlm::MemType::UM` so tests and benchmarks can link.
4. Re-run CMake configure after adding source files.
5. Ensure the corresponding `qlm::` operation and unit test exist; keep arithmetic/indexing semantics consistent with the GPU kernel (for example, vector `Conv` reverses the kernel, matrix `Conv` does not).
