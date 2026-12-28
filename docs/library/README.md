# Library API

MVOp is a header + static CUDA library in namespace `qlm`. Public headers live in `lib/include`; kernels are precompiled in the `MVOp` static library for `MemType::GPU` and `MemType::UM`.

## Headers

| Header | Contents |
| --- | --- |
| `matrix_vector_op.hpp` | Umbrella header: `Vector`, `Array`, `Matrix` classes; vector generic, DSP, and AI operations; matrix image `Conv`; also defines `USED_CONST_MEM_BYTES` (16 KiB) and includes `thread_pool.hpp`. |
| `matrix/matrix_generic.hpp` | Declares matrix `Dot` (matrix multiplication). Not re-exported by `matrix_vector_op.hpp`; include it explicitly when using `qlm::Dot` with matrices. |
| `vector/vector.hpp` | `qlm::Vector<MemType>`. |
| `vector/array.hpp` | `qlm::Array<N, MemType>` small fixed-size float array. |
| `matrix/matrix.hpp` | `qlm::Matrix<MemType>`. |
| `types.hpp` | `MemType`, `BroadCast`, `Norm_t`, `ConvMode`, `ActivationMode`. |
| `memory.hpp` | `AllocMemory`, `CopyMemory`, `FreeMemory`, `SetMemory`. |

Namespace: `qlm`.

## Quick start

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const int n = 1024;

    qlm::Vector<qlm::MemType::GPU> a(n), b(n), c(n);
    a.RandomInit(-1.0f, 1.0f);
    b.RandomInit(0.0f, 1.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Add(a, b, c, stream);        // c = a + b
    cudaStreamSynchronize(stream);

    float first = c.Get(0);           // synchronous copy back to host
    c.Print();

    cudaStreamDestroy(stream);
    return 0;
}
```

All arithmetic is `float` (`float*` storage). Functions take `cudaStream_t stream = 0`; kernels are enqueued asynchronously on that stream and the caller must synchronize before reading results from the host. See [types-and-memory.md](types-and-memory.md) for the memory model, stream rules, and error semantics.

## Feature map

### Vector

- [Vector and Array classes](vector/README.md)
- [Elementwise, scalar, Sum, and Mean operations](vector/generic.md)
- [1D Convolution (`Conv`)](vector/dsp.md)
- [Activation functions](vector/ai.md)

### Matrix

- [Matrix class](matrix/README.md)
- [Matrix multiplication (`Dot`)](matrix/generic.md)
- [2D Convolution (`Conv`)](matrix/image.md)

## Implementation status

The headers declare more API than is currently compiled into the library:

| Area | Implemented and instantiated (`GPU`, `UM`) | Declared but not yet defined in `lib/source` |
| --- | --- | --- |
| Vector elementwise | `Add`, `Sub`, `Mul`, `Div` (vector-vector and vector-`Array<1>`) | — |
| Vector reductions | `Sum`, `Mean` | `Cov`, `Corr`, `Dot`, `Angle`, `Mag`, `Unit`, `Var`, `Min`, `Max`, `MinMax`, `Norm`, `ArgMin`, `ArgMax`, `ArgMinMax`, `WeightedSum` |
| Vector DSP/AI | `Conv`, `Activation` | — |
| Matrix | `Dot`, `Conv` | — |
| Memory helpers | `AllocMemory`, `CopyMemory`, `FreeMemory`, `SetMemory` | — |

Calling a declared-but-undefined function results in a linker error. Calling an implemented GPU operation with `MemType::CPU` or `MemType::PINNED` also links/fails because explicit template instantiations exist only for `MemType::GPU` and `MemType::UM`; use `test::` reference functions for CPU comparisons instead.

## Design conventions

- `const` inputs, mutable `dst`/`output`. Aliasing input and output buffers (in-place operations) is not validated and should be avoided.
- Dimensions are passed via the objects themselves. Most kernels use a minimal dimension (for example elementwise uses `min(src0.Length(), src1.Length())`) and do **not** validate that shapes match or that the destination is large enough. Allocate outputs to the documented shape.
- Operations do not synchronize or check CUDA launch errors (except `SetMemory` and `Conv`, which throw on some failures). Call `cudaStreamSynchronize` and/or `cudaGetLastError` in your application.
- `Conv` (vector and matrix) copies its kernel into the shared module constant memory symbol `CudaConstMem_ptr` before launching kernels; kernel bytes must be `<= USED_CONST_MEM_BYTES` (16,384 bytes). Concurrent `Conv` calls on different streams are not isolated.
