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
| `SetValues(float value, cudaStream_t stream = 0)` | Fill all elements with `value` via `SetMemory`. For `GPU` and `UM` the fill is enqueued on `stream`; for `CPU` and `PINNED` it runs on the host. |
| `PrefetchToGPU()` / `PrefetchToCPU()` | Unified-memory hints; no-op for other memory types. |
| `Print()` / `RandomInit(min, max, seed = std::random_device{}(), stream = 0)` | Print elements / uniform random fill; see [Random initialization](#random-initialization). |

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
| `Print()` / `RandomInit(min, max)` | Print elements / random fill forwarded to the underlying `Vector`. |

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
| `SetValues(float value, cudaStream_t stream = 0)` | Fill the entire allocation (`rows * stride` floats, including padding) with `value` via `SetMemory`. For `GPU` and `UM` the fill is enqueued on `stream`; for `CPU` and `PINNED` it runs on the host. |
| `PrefetchToGPU()` / `PrefetchToCPU()` | Unified-memory hints. |
| `Print()` / `RandomInit(min, max, seed = std::random_device{}(), stream = 0)` | Print rows / uniform random fill of the entire allocation (`rows * stride` floats, including padding); see [Random initialization](#random-initialization). |

### Random initialization

`Vector::RandomInit` and `Matrix::RandomInit` fill their storage with uniform pseudo-random values in the requested range:

```cpp
template<MemType mem_type>
void RandomInit(float min_value, float max_value,
                unsigned long long seed = std::random_device{}(),
                cudaStream_t stream = 0);
```

- `CPU` and `PINNED` memory: generated on the host with `std::mt19937_64` and `std::uniform_real_distribution<float>`, writing directly to the storage pointer. This is synchronous.
- `GPU` and `UM` memory: generated on the device with cuRAND using `curandStatePhilox4_32_10_t`. Each thread initializes one state from `(seed, thread_id)` and generates four values per `curand_uniform4` call, stored with vectorized `float4` writes inside a capped grid-stride loop. The kernel is enqueued on `stream`. When the buffer needs more than the grid cap (1024 blocks of 256 threads), the grid-stride loop lets each thread process additional `float4` groups, so every element is still written exactly once.
- The device path requires the base pointer to be 16-byte aligned for the `float4` stores. `Vector` and `Matrix` allocations from `cudaMalloc`/`cudaMallocManaged` satisfy this; the internal `qlm::FillUniform` helper must not be given an unaligned slice.
- `UM` waits for the kernel to finish before returning so host reads are immediately valid. `GPU` returns asynchronously; call `cudaStreamSynchronize(stream)` before reading the results.
- `Matrix` fills the whole allocation (`rows * stride` floats, including padding), matching `SetValues`.
- The CPU and GPU implementations use different generators. A fixed seed is reproducible per backend only when the length, memory type, launch configuration (block size / grid cap), and CUDA implementation stay the same; changing the size or grid configuration changes which thread sequence produces which element. CPU and GPU produce different value sequences for the same seed, and the sequence is not index-stable across configurations. Without a seed argument, a fresh seed is drawn with `std::random_device`.
- Values are drawn uniformly from `[min_value, max_value)`; floating-point rounding may produce the upper endpoint (`max_value`).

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
