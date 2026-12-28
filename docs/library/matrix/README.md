# Matrix API

Header: `matrix/matrix.hpp` (also included by the umbrella `matrix_vector_op.hpp`).

## `qlm::Matrix<MemType>`

```cpp
template<qlm::MemType mem_type>
class qlm::Matrix;
```

A row-major 2D array of `float` with an explicit leading dimension (stride). Storage is allocated in `mem_type` and released by the destructor.

Data layout: logical element `(r, c)` lives at `data[r * stride + c]`. `Alloc` allocates `rows * stride` floats. A stride larger than `columns` adds padding between rows (useful for alignment or sub-matrices); `stride` is never smaller than `columns`.

### Construction and ownership

| Member | Behavior |
| --- | --- |
| `Matrix()` | Empty matrix (`rows = columns = stride = 0`, `Data() == nullptr`). |
| `Matrix(int rows, int columns, int stride = -1)` | Calls `Alloc(rows, columns, stride)`. |
| `Matrix(const Matrix& other)` | Deep copy, preserving `rows`, `columns`, and `stride`, copying `stride * rows` floats. |
| `Matrix(Matrix&& other) noexcept` | Transfers ownership; source is reset to empty dims/null pointer. |
| `Matrix& operator=(const Matrix&)` | Deep copy via copy-and-move. |
| `Matrix& operator=(Matrix&&) noexcept` | Frees current storage, then steals `other`'s pointer and dimensions. |
| `~Matrix()` | Frees storage with `FreeMemory`. |

### Dimensions, allocation, and data access

| Member | Description |
| --- | --- |
| `float* Data()` / `const float* Data() const` | Raw row-major pointer. |
| `void Set(int r, int c, float value)` | Writes element `(r, c)` via synchronous copy. Out-of-range indices are ignored. |
| `float Get(int r, int c) const` | Reads element `(r, c)`. Returns signaling NaN if out of range. |
| `int Rows() const` | Number of rows. |
| `int Columns() const` | Logical columns per row. |
| `int Stride() const` | Leading dimension in floats (`>= Columns()` when non-empty). |
| `void Alloc(int rows, int columns, int stride = -1)` | Frees existing storage and allocates. Does nothing (stays empty) unless `rows > 0 && columns > 0`. Effective stride is `stride` if `stride > 0 && stride >= columns`, otherwise `columns`. |
| `void FromCPU(const float* src, int rows, int columns, int stride = -1)` | Reallocates with `Alloc(rows, columns, stride)` and copies each row of `columns` floats from a **tightly packed** source (`src[r * columns + c]`) into destination row `r * dst_stride`. The `stride` argument is the destination stride, not the source stride. |
| `void ToCPU(float* dst, int rows, int columns) const` | Copies each row of `columns` floats to a tightly packed host destination (`dst[r * columns + c]`). Does nothing unless `rows == Rows() && columns == Columns()` and pointers are valid. |

Copying to/from a padded `Matrix` uses `FromCPU`/`ToCPU` (which handle stride); there is no overload that accepts a source with arbitrary stride.

### Unified memory hints and utilities

| Member | Description |
| --- | --- |
| `void PrefetchToGPU() const` | `MemType::UM` only; prefetches `rows * stride * sizeof(float)` bytes to the current device as a hint. Errors ignored. |
| `void PrefetchToCPU() const` | `MemType::UM` only; prefetches backing storage to `cudaCpuDeviceId`. |
| `void Print() const` | Prints rows to `std::cout`, one line per row, fixed formatting. |
| `void RandomInit(float min_value, float max_value)` | Fills all logical elements with uniform random values using element-wise `Set`. |

### Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const int rows = 4;
    const int cols = 5;
    const int stride = 8; // padded rows

    // GPU-compatible matrix with padding
    qlm::Matrix<qlm::MemType::UM> mat(rows, cols, stride);
    mat.RandomInit(-1.0f, 1.0f);

    float packed[rows * cols];
    mat.ToCPU(packed, rows, cols);

    // Copy back from tightly packed host data; destination keeps padding
    qlm::Matrix<qlm::MemType::UM> copy;
    copy.FromCPU(packed, rows, cols, stride);

    return copy.Stride() == stride ? 0 : 1;
}
```

Unit tests verify matrix operations on unpadded and padded (`stride > columns`) layouts; see [generic.md](generic.md), [image.md](image.md), and [tests/unit-tests.md](../../tests/unit-tests.md).
