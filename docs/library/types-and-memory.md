# Types and Memory Model

Source: `lib/include/types.hpp`, `lib/include/memory.hpp`, `lib/source/SetMemory.cu`, `lib/source/global.cu`.

## Memory types (`qlm::MemType`)

`Vector<MemType>`, `Array<N, MemType>`, and `Matrix<MemType>` are templated on memory location.

| `MemType` | Allocation | Host accessible? | Notes |
| --- | --- | --- | --- |
| `MemType::CPU` | `new float[length]` | Yes | Pageable host memory. `Get`/`Set` use `memcpy`. |
| `MemType::GPU` | `cudaMalloc` | No | Device memory. Host reads/writes use synchronous `cudaMemcpy`. |
| `MemType::UM` | `cudaMallocManaged` | Yes | Unified memory; supports `PrefetchToGPU()` / `PrefetchToCPU()` hints. |
| `MemType::PINNED` | `cudaMallocHost` | Yes | Pinned (page-locked) host memory. |

> GPU kernels (`Add`, `Sub`, `Mul`, `Div`, `Sum`, `Mean`, `Conv`, `Activation`, `Dot`) are explicitly instantiated only for `MemType::GPU` and `MemType::UM`. `CPU` and `PINNED` work with the container classes and memory helpers but not with the precompiled GPU operations.

## Enums

### `qlm::ConvMode`

| Value | Output length (1D vector, input `n`, kernel `m`) | Output shape (2D matrix, source `R x C`, kernel `kr x kc`) |
| --- | --- | --- |
| `FULL` | `n + m - 1` | `(R + kr - 1) x (C + kc - 1)` |
| `SAME` | `n` | `R x C` |
| `VALID` | `max(0, n - m + 1)` | `max(0, R - kr + 1) x max(0, C - kc + 1)` |

You must pre-allocate the output with the corresponding shape.

### `qlm::ActivationMode`

`STEP`, `LINEAR`, `SIGMOID`, `RELU`, `TANH`, `LEAKY_RELU`, `SWISH`, `ELU`, `GELU`. See [vector/ai.md](vector/ai.md) for formulas.

### Reserved enums

`qlm::BroadCast` (`BROAD_CAST_ROW`, `BROAD_CAST_COLUMN`) and `qlm::Norm_t` (`L1_NORM`, `L2_NORM`, `INF_NORM`) exist in `types.hpp` for planned broadcast and norm APIs; no implemented operation currently consumes them.

## Constants

- `USED_CONST_MEM_BYTES` = `16 * 1024` (16,384 bytes). Defines the size of the CUDA constant-memory buffer `CudaConstMem_ptr` used to pass convolution kernels.
- `Matrix`/`Vector` lengths and strides are `int`; kernel byte limits are checked in `Conv` against `USED_CONST_MEM_BYTES`.

## Memory helpers (`namespace qlm`)

### `float* AllocMemory(std::size_t length, MemType mem_type)`

Allocates `length` floats with the allocator for `mem_type`. Returns `nullptr` when `length == 0`.

- `CPU`: `new float[length]` (throws `std::bad_alloc` on failure).
- `GPU`: `cudaMalloc(&ptr, length * sizeof(float))`.
- `PINNED`: `cudaMallocHost(...)`.
- `UM`: `cudaMallocManaged(...)`.
- CUDA allocation failures throw `std::bad_alloc`.
- Unknown `MemType`: throws `std::invalid_argument`.

### `void CopyMemory(float* dst, const float* src, std::size_t length, MemType dst_mem_type, MemType src_mem_type)`

Copies `length` floats synchronously. Null pointers or zero length are no-ops.

- Both `dst` and `src` host-accessible (`CPU`, `PINNED`, `UM`): `std::memcpy`.
- Otherwise uses `cudaMemcpy` with the copy direction selected as follows:
  - host-accessible destination, device source: `cudaMemcpyDeviceToHost`
  - device destination, host-accessible source: `cudaMemcpyHostToDevice`
  - both device: `cudaMemcpyDeviceToDevice`
- CUDA copy failure throws `std::runtime_error` with `cudaGetErrorString(err)`.
- This helper is synchronous and does not take a stream.

### `void SetMemory(float* ptr, std::size_t length, float value, MemType mem_type, cudaStream_t stream = 0)`

Fills `length` floats with `value`. Null pointer or zero length is a no-op.

- `CPU`, `PINNED`, `UM`: synchronous host `std::fill`.
- `GPU`: enqueues a fill kernel asynchronously on `stream`. It clears pre-existing sticky CUDA errors, checks the launch, and throws `std::runtime_error` if launching fails.
- Unknown `MemType`: throws `std::invalid_argument`.

### `void FreeMemory(float*& ptr, MemType mem_type) noexcept`

Frees and nulls `ptr`: `delete[]` for `CPU`, `cudaFree` for `GPU`/`UM`, `cudaFreeHost` for `PINNED`. `nullptr` is a no-op.

## Streams and synchronization

- All operation functions accept `cudaStream_t stream = 0`. They launch kernels on that stream and **do not synchronize**.
- `FromCPU`, `ToCPU`, `Get`, `Set`, and `CopyMemory` use synchronous `cudaMemcpy`/`memcpy` and are not ordered with an application stream in the same way as kernels. Synchronize the stream before host reads after GPU work.
- Constant-memory copies for `Conv` (`cudaMemcpyToSymbol`) happen on the host/default stream before the kernel launch; concurrent convolutions on multiple streams can overwrite each other's kernel data.
- `PrefetchToGPU` / `PrefetchToCPU` (only compiled for `MemType::UM`) are hints; failures are ignored.

## Error handling summary

| Situation | Behavior |
| --- | --- |
| `Vector::Set` / `Matrix::Set` out-of-range | Silently ignored. |
| `Vector::Get` / `Matrix::Get` out-of-range | Returns signaling NaN (`std::numeric_limits<float>::signaling_NaN()`). |
| `Vector::ToCPU` with mismatched length, or `Matrix::ToCPU` with mismatched rows/cols | Silently does nothing (guarded by null/size checks). |
| `AllocMemory` CUDA error / `Vec`/`Matrix::Alloc` | Throws `std::bad_alloc`. |
| `CopyMemory` CUDA error | Throws `std::runtime_error`. |
| Unknown `MemType` in memory helpers | Throws `std::invalid_argument`. |
| `Conv` kernel larger than `USED_CONST_MEM_BYTES` | Throws `std::runtime_error`. |
| Vector `Conv` with `kernel.Length() > input.Length()` | Throws `std::runtime_error`. |
| `SetMemory` GPU launch failure / `Conv` `cudaMemcpyToSymbol` failure | Throws `std::runtime_error`. |
| Other kernel launches (`Add`, `Dot`, `Activation`, ...) | No launch-error check inside MVOp; inspect `cudaGetLastError()` / synchronize in the caller. |
