# Containers

The container classes are templated on `qlm::MemType` and store `float` values. `Vector` and `Matrix` are copyable and movable (copy is deep; a moved-from object is empty). `Array` is copyable and fixed-size. Include them through `matrix_vector_op.hpp` or their individual headers.

## `qlm::Vector<MemType>`

Header: `vector/vector.hpp`. One-dimensional dynamic array.

| Member | Description |
| --- | --- |
| `Vector()` / `Vector(int length)` | Empty vector / allocate `length` floats. |
| `Data()` | Raw pointer to storage. |
| `Set(int i, float value)` / `Get(int i)` | Write/read one element; bounds behavior is in [Errors](types-and-memory.md#errors). |
| `Length()` | Number of elements. |
| `Alloc(int len)` | Free current storage and allocate `len` floats. |
| `FromCPU(const float* src, int len)` | Reallocate to `len` and copy from host. |
| `ToCPU(float* dst, int len)` | Copy to host; does nothing unless `len == Length()`. |
| `Zeros(cudaStream_t stream = 0)` / `SetValues(float value, cudaStream_t stream = 0)` | Fill all elements with `0` / `value` via `SetMemory`. For `GPU` and `UM` the fill is enqueued on `stream`; for `CPU` and `PINNED` it runs on the host. |
| `PrefetchToGPU()` / `PrefetchToCPU()` | Unified-memory hints; no-op for other memory types. |
| `Print()` / `RandomInit(min, max)` | Print elements / per-element random fill (slow; see warnings). |

## `qlm::Array<N, MemType>`

Header: `vector/array.hpp`. Fixed-size array of `N` floats (`N > 0`), backed by a `Vector` of length `N`. `Array<1, MemType>` is the scalar type for vector-scalar operations and reductions.

| Member | Description |
| --- | --- |
| `Array()` | Allocates `N` elements. |
| `Length()` | `static constexpr int`, returns `N`. |
| `Data()` | Raw storage pointer. |
| `Set(int i, float value)` / `Get(int i)` | Single-element access. |
| `FromCPU(const float* src)` / `ToCPU(float* dst)` | Copy exactly `N` floats from/to host. |
| `PrefetchToGPU()` / `PrefetchToCPU()` | Unified-memory hints. |
| `Print()` / `RandomInit(min, max)` | Print elements / random fill. |

## `qlm::Matrix<MemType>`

Header: `matrix/matrix.hpp`. Row-major 2D array with a leading dimension (`stride`). Element `(r, c)` is at `data[r * stride + c]`; allocation is `rows * stride` floats.

| Member | Description |
| --- | --- |
| `Matrix()` / `Matrix(int rows, int columns, int stride = -1)` | Empty / allocate with optional stride. |
| `Data()` | Raw pointer to storage. |
| `Set(int r, int c, float value)` / `Get(int r, int c)` | Write/read one element. |
| `Rows()` / `Columns()` / `Stride()` | Dimensions and leading dimension. |
| `Alloc(int rows, int columns, int stride = -1)` | Free and allocate. If `stride` is positive and at least `columns`, it is used; otherwise `stride = columns`. |
| `FromCPU(const float* src, int rows, int columns, int stride = -1)` | Allocate and copy from a tightly packed source (`src[r * columns + c]`) into destination rows with the chosen stride. |
| `ToCPU(float* dst, int rows, int columns)` | Copy to a tightly packed host buffer; does nothing unless dimensions match. |
| `Zeros(cudaStream_t stream = 0)` / `SetValues(float value, cudaStream_t stream = 0)` | Fill the entire allocation (`rows * stride` floats, including padding) with `0` / `value` via `SetMemory`. For `GPU` and `UM` the fill is enqueued on `stream`; for `CPU` and `PINNED` it runs on the host. |
| `PrefetchToGPU()` / `PrefetchToCPU()` | Unified-memory hints. |
| `Print()` / `RandomInit(min, max)` | Print rows / random fill (slow; see warnings). |

### Stride example

```cpp
#include "matrix_vector_op.hpp"

int main()
{
    const float host[6] = {1, 2, 3, 4, 5, 6};
    qlm::Matrix<qlm::MemType::UM> m(2, 3, 5); // 2 rows, 3 columns, stride 5

    // Data() has 2 * 5 = 10 floats; (r, c) is at Data()[r * 5 + c].
    m.FromCPU(host, 2, 3, 5);

    float out[6];
    m.ToCPU(out, 2, 3); // packed back to rows of 3
    return 0;
}
```
