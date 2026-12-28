# Vector API

Headers:

```cpp
#include "vector/vector.hpp"   // qlm::Vector<MemType>
#include "vector/array.hpp"    // qlm::Array<N, MemType> (also includes vector.hpp)
```

Or include the umbrella header `matrix_vector_op.hpp`.

All storage is `float`. Both classes are RAII wrappers over `qlm::AllocMemory`/`FreeMemory` and release memory in their destructors.

## `qlm::Vector<MemType>`

```cpp
template<qlm::MemType mem_type>
class qlm::Vector;
```

A one-dimensional dynamic array of `float` allocated in `mem_type` (`CPU`, `GPU`, `UM`, or `PINNED`).

### Construction and assignment

| Member | Behavior |
| --- | --- |
| `Vector()` | Empty vector: `Data() == nullptr`, `Length() == 0`. |
| `Vector(int length)` | Calls `Alloc(length)`. |
| `Vector(const Vector& other)` | Deep copy (allocates and copies if the source has data). |
| `Vector(Vector&& other) noexcept` | Transfers ownership; source becomes empty (`nullptr`, length 0). |
| `Vector& operator=(const Vector&)` | Deep copy via copy-and-move. |
| `Vector& operator=(Vector&&) noexcept` | Frees current storage, then moves from `other`. |
| `~Vector()` | Frees data with `FreeMemory`. |

### Element access and host transfer

| Member | Description |
| --- | --- |
| `float* Data()` / `const float* Data() const` | Raw pointer to storage. Use for kernel input/output; no bounds information. |
| `void Set(int i, float value)` | Writes one element through `CopyMemory<mem_type -> CPU>`. Out-of-range `i` is ignored. |
| `float Get(int i) const` | Reads one element synchronously from storage. Returns `std::numeric_limits<float>::signaling_NaN()` if out of range. |
| `int Length() const` | Number of elements. |
| `void Alloc(int len)` | Frees existing storage and allocates `len` elements (`len <= 0` leaves it empty). |
| `void FromCPU(const float* src, int len)` | Reallocates to `len` and copies `src[0..len)` into storage. No copy if `src == nullptr`. |
| `void ToCPU(float* dst, int len) const` | Copies `len` elements to `dst`. Does nothing unless `len == Length()` and both pointers are non-null. |

`Set`/`Get`/`FromCPU`/`ToCPU` use synchronous CUDA copies for `GPU` storage, so they implicitly wait for prior device work on the default copy path. For performance paths, operate on `Data()` and synchronize the stream yourself.

### Unified memory hints and utilities

| Member | Description |
| --- | --- |
| `void PrefetchToGPU() const` | For `MemType::UM` only: calls `cudaMemPrefetchAsync(data, bytes, current_device)` as a hint; errors are ignored. No-op for other memory types. |
| `void PrefetchToCPU() const` | For `MemType::UM` only: prefetches to `cudaCpuDeviceId`; errors are not checked. |
| `void Print() const` | Prints elements to `std::cout` with fixed formatting and up to 5 decimal places adjusted by magnitude. Does not print a trailing newline. |
| `void RandomInit(float min_value, float max_value)` | Fills elements element-by-element (`Set`) with `std::mt19937` + `std::uniform_real_distribution<float>(min_value, max_value)`. |

### Example

```cpp
#include <cuda_runtime.h>
#include <vector>
#include "matrix_vector_op.hpp"

int main()
{
    const int n = 1 << 20;
    qlm::Vector<qlm::MemType::UM> x(n), y(n), z(n);
    x.RandomInit(-10.0f, 10.0f);
    y.RandomInit(-10.0f, 10.0f);

    x.PrefetchToGPU();
    y.PrefetchToGPU();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Add(x, y, z, stream);      // z = x + y on stream
    cudaStreamSynchronize(stream);

    std::vector<float> host(n);
    z.ToCPU(host.data(), n);

    cudaStreamDestroy(stream);
    return 0;
}
```

## `qlm::Array<N, MemType>`

```cpp
template<int N, qlm::MemType mem_type>
class qlm::Array;
```

Fixed-size array of `N` floats (`static_assert(N > 0)`), backed by a `qlm::Vector<mem_type>` of length `N`. It is mainly used as the scalar container for vector-scalar operations and reductions (`Array<1, mem_type>`).

| Member | Behavior |
| --- | --- |
| `Array()` | Default constructor; the backing vector is initialized with length `N`. |
| `Array(const Array& other) = default` | Copies the backing vector. |
| `static constexpr int Length()` | Returns `N` (compile-time). |
| `float* Data()` / `const float* Data() const` | Raw storage pointer. |
| `void Set(int i, float value)` / `float Get(int i) const` | Single-element access with the same bounds behavior as `Vector`. |
| `void FromCPU(const float* src)` | Copies exactly `N` floats from host to storage. |
| `void ToCPU(float* dst) const` | Copies exactly `N` floats to host. |
| `void PrefetchToGPU() const` / `void PrefetchToCPU() const` | Unified-memory hints forwarded to the backing vector. |
| `void Print() const` | Prints elements via the backing vector. |
| `void RandomInit(float min_value, float max_value)` | Randomizes all `N` elements. |

There is no move constructor/assignment declared; copy assignment uses the implicitly generated member operations.

### Scalar example

```cpp
qlm::Array<1, qlm::MemType::UM> scalar;
scalar.Set(0, 2.5f);
qlm::Mul(src, scalar, dst);         // dst[i] = src[i] * 2.5f, default stream
float value = scalar.Get(0);
```

> For `MemType::GPU` scalars passed to vector-scalar operations, the kernel launcher reads the scalar with `val.Get(0)` on the host, which performs a synchronous D2H copy before launching the kernel. Prefer `Array<1, MemType::UM>` or host-accessible scalar storage when latency matters.
