---
name: CUDA Stream Operations
description: Use when calling, modifying, or reviewing MVOp vector or matrix operations that use CUDA streams, unified memory, or asynchronous execution so kernels stay on the caller's stream without hidden synchronization.
---

# CUDA Stream Operations

## Contract

- Every public vector and matrix operation accepts `cudaStream_t stream = 0` and launches its kernel on that stream.
- Do not add unified-memory prefetch or blocking synchronization inside vector or matrix dispatchers. These were removed from:
  - `lib/source/vector/vector_processor/VectorProcessor_Elementwise.hpp`
  - `lib/source/vector/vector_processor/VectorProcessor_Activationfunction.hpp`
  - `lib/source/vector/Vector_Sum.cu`
  - `lib/source/vector/Vector_Mean.cu`
  - `lib/source/vector/Vector_Conv.cu`
  - `lib/source/matrix/Matrix_Dot.cu`
  - `lib/source/matrix/Matrix_Conv.cu`
- Callers and tests own the stream lifecycle: create it, pass it to the `qlm::` operation, call `cudaStreamSynchronize(stream)` before reading results or ending GPU timing, then destroy it.
- `qlm::SetMemory(ptr, length, value, mem_type, stream = 0)`:
  - `CPU`, `PINNED`, and `UM` use host `std::fill`.
  - `GPU` launches `SetMemory_Cuda` on the supplied stream and checks the launch error.
  - Always pass the `MemType` matching the allocation.
- Accumulating operations:
  - `Sum` uses `atomicAdd` into the destination without zeroing it.
  - Direct callers of `Sum` must initialize the result first, e.g. `qlm::SetMemory(result.Data(), 1, 0.0f, mem_type, stream)`.
  - `Mean` initializes internally with `SetMemory`, then calls `Sum` and `Div_Cuda` on the same stream.
- Unified memory coherence: host initialization (`RandomInit`, `SetMemory`) completes before kernel launch in program order; synchronize the stream before reading UM results on the host (`Get`, `TestCompare`).

## Applying the pattern

### Library dispatcher

```cpp
template<MemType mem_type, auto Op>
static inline void VectorProcessor_OpName(
    const Vector<mem_type>& src0,
    const Vector<mem_type>& src1,
    Vector<mem_type>& dst,
    cudaStream_t stream)
{
    const int length = std::min(src0.Length(), src1.Length());
    const int block_size = 256;
    const int num_blocks = (length + block_size - 1) / block_size;
    VectorElementwise_Cuda<Op><<<num_blocks, block_size, 0, stream>>>(
        src0.Data(), src1.Data(), dst.Data(), length);
}
```

No `PrefetchToGPU()` call and no `cudaDeviceSynchronize()` in the dispatcher. Matrix dispatchers (`Matrix_Dot.cu`, `Matrix_Conv.cu`) follow the same pattern.

### Caller / unit test

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);

timer_gpu.Start();
qlm::Add(src1, src2, dst_gpu, stream);
cudaStreamSynchronize(stream);
timer_gpu.End();

bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
EXPECT_EQ(res, true);

cudaStreamDestroy(stream);
```

For accumulating operations:

```cpp
qlm::SetMemory(dst_gpu.Data(), 1, 0.0f, qlm::MemType::UM);
timer_gpu.Start();
qlm::Sum(src, dst_gpu, stream);
cudaStreamSynchronize(stream);
timer_gpu.End();
```

## Verification

Check that vector and matrix sources contain no library-side prefetch or device synchronization:

```powershell
Get-ChildItem lib\source\vector, lib\source\matrix -Recurse -Include *.cu,*.hpp | Select-String -Pattern "PrefetchToGPU|cudaDeviceSynchronize"
```

Expected: no matches in vector or matrix sources. (`PrefetchToGPU()` remains in the `Vector` and `Matrix` APIs.)

Check that tests create, synchronize, and destroy streams:

```powershell
Get-ChildItem tests\unit_tests\source\vector, tests\unit_tests\source\matrix -Recurse -File | Select-String -Pattern "cudaStreamCreate|cudaStreamSynchronize|cudaStreamDestroy"
```

Rebuild `MVOp` and the affected test target with `--config Release`, then run the test.

## Pitfalls

- Creating a stream but calling `qlm::Op(...)` without passing the stream, then synchronizing an unused stream.
- Forgetting `cudaStreamDestroy(stream)`.
- Passing the wrong `MemType` to `SetMemory` (for example, filling a host allocation through the GPU kernel path).
- Reading unified-memory results before `cudaStreamSynchronize(stream)`.
- Re-adding `cudaDeviceSynchronize()` inside a dispatcher to make a test pass instead of synchronizing in the caller/test.
- `Conv` copies the kernel to constant memory with host-synchronous `cudaMemcpyToSymbol` before launching on the supplied stream; avoid concurrent `Conv` calls on different streams without external serialization because they share constant memory.
