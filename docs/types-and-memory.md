# Types and Memory

Memory helpers are declared in `lib/include/memory.hpp`; memory types and enums in `lib/include/types.hpp`.

## Memory types (`qlm::MemType`)

| `MemType` | Allocation | Host-accessible | Notes |
| --- | --- | --- | --- |
| `CPU` | `new float[length]` | Yes | Pageable host memory. |
| `GPU` | `cudaMalloc` | No | Device memory. |
| `UM` | `cudaMallocManaged` | Yes | Unified memory; supports prefetch hints. |
| `PINNED` | `cudaMallocHost` | Yes | Pinned (page-locked) host memory. |

Containers and memory helpers support all four memory types. GPU operation kernels are compiled only for `MemType::GPU` and `MemType::UM`.

## Enums

- `qlm::ConvMode`: `FULL`, `SAME`, `VALID`. Output sizes are documented on the [vector Conv](functions/vector-conv.md) and [matrix Conv](functions/matrix-conv.md) pages.
- `qlm::ActivationMode`: `STEP`, `LINEAR`, `SIGMOID`, `RELU`, `TANH`, `LEAKY_RELU`, `SWISH`, `ELU`, `GELU`. Formulas are on the [activation](functions/activation.md) page.
- `qlm::BroadCast` and `qlm::Norm_t` exist in `types.hpp` but no implemented function uses them.

## Memory helpers

All functions are in namespace `qlm`.

| Function | Behavior |
| --- | --- |
| `AllocMemory(std::size_t length, MemType)` | Allocates `length` floats with the matching allocator; returns `nullptr` when `length == 0`. Throws `std::bad_alloc` on CUDA allocation failure and `std::invalid_argument` for an unknown memory type. |
| `CopyMemory(float* dst, const float* src, std::size_t length, MemType dst_type, MemType src_type)` | Null pointers or zero length do nothing. Host-accessible to host-accessible (`CPU`/`PINNED`/`UM`) uses `std::memcpy`: this is a host copy and does not wait for GPU stream work. Host/device and device/device copies use `cudaMemcpy`; device-to-device copies do not block the host. Throws `std::runtime_error` on copy failure and `std::invalid_argument` for an unknown type. |
| `SetMemory(float* ptr, std::size_t length, float value, MemType, cudaStream_t stream = 0)` | Fills `length` floats with `value`; null pointers or zero length do nothing. For `CPU`, `PINNED`, and `UM` it fills immediately on the host and ignores `stream`. For `GPU` it enqueues a fill kernel on `stream` and throws `std::runtime_error` if launch fails. |
| `FreeMemory(float*& ptr, MemType) noexcept` | Frees and nulls `ptr` (`delete[]`, `cudaFree`, or `cudaFreeHost`). `nullptr` is a no-op. |

## Streams and warnings

- **Synchronize before reading results.** Operations accept `cudaStream_t stream = 0`, enqueue work, and return before the GPU finishes. Call `cudaStreamSynchronize(stream)` or `cudaDeviceSynchronize()` before reading results on the host or reusing a buffer elsewhere.
- **`UM` scalars in vector-scalar operations.** These operations call `val.Get(0)` on the host to read the scalar. If the scalar was produced by an earlier asynchronous GPU call (for example a `Mean` result), synchronize first; otherwise the host copy can use a stale value.
- **`UM` and `SetMemory`.** `SetMemory` fills `UM` memory immediately on the host and does not respect the stream. If the stream still uses that buffer, synchronize before calling `SetMemory`.
- **`Sum` accumulates.** `Sum` adds into `result[0]` and does not zero it; set it to zero before every call. `Mean` zeroes its destination itself.
- **`Conv` is not concurrency-safe.** Vector `Conv` and matrix `Conv` share one kernel buffer limited to 4096 floats (16 KiB). Do not run `Conv` calls concurrently on different streams.
- **`RandomInit` is slow.** It writes one element at a time through `Set`; use it only for tiny examples.
- **In-place use is not tested.** Do not rely on `dst` aliasing an input buffer; use separate buffers.

## Errors

| Situation | Result |
| --- | --- |
| `Vector::Set` / `Matrix::Set` out of range | Ignored. |
| `Vector::Get` / `Matrix::Get` out of range | Returns signaling NaN. |
| `Vector::ToCPU` length mismatch or `Matrix::ToCPU` dimension mismatch | Does nothing. |
| Memory allocation failure | Throws `std::bad_alloc`. |
| `CopyMemory` failure | Throws `std::runtime_error`. |
| Unknown `MemType` in a memory helper | Throws `std::invalid_argument`. |
| `Conv` kernel exceeds 4096 floats (16 KiB) | Throws `std::runtime_error`. |
| Vector `Conv` kernel longer than input | Throws `std::runtime_error`. |
| `SetMemory` GPU launch failure or `Conv` constant-copy failure | Throws `std::runtime_error`. |
| Other operation launches | MVOp does not check launch errors; call `cudaGetLastError()` or synchronize in the caller. |
