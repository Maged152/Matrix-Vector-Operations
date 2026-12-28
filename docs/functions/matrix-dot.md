# Matrix Multiplication (`Dot`)

`Dot` multiplies two matrices: `C[r, c] = sum_k A[r, k] * B[k, c]`.

Implementation: [Matrix_Dot.cu](../../lib/source/matrix/Matrix_Dot.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix/matrix_generic.hpp" // not included by matrix_vector_op.hpp

template<MemType mem_type>
void Dot(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1,
         Matrix<mem_type>& dst, cudaStream_t stream = 0);
```

Namespace: `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `src0` | Left matrix, shape `M x K`. |
| `src1` | Right matrix, shape `K x N`. |
| `dst` | Output matrix, shape `M x N`. |
| `stream` | CUDA stream for the kernel launch; default `0`. |

## Example

```cpp
#include <cuda_runtime.h>
#include "matrix/matrix_generic.hpp"

int main()
{
    const float a[6] = {1, 2, 3, 4, 5, 6};       // 2 x 3
    const float b[6] = {7, 8, 9, 10, 11, 12};    // 3 x 2

    qlm::Matrix<qlm::MemType::GPU> A, B, C(2, 2);
    A.FromCPU(a, 2, 3);
    B.FromCPU(b, 3, 2);

    qlm::Dot(A, B, C);
    cudaDeviceSynchronize();

    float out[4];
    C.ToCPU(out, 2, 2); // {58, 64, 139, 154}
    return 0;
}
```

## Notes

- Shapes are `M x K` times `K x N` producing `M x N`. MVOp does not validate that the inner dimensions or `dst` dimensions match; allocate the right shapes.
- Matrices may use padded strides (`Matrix::Stride()`).
- Include `matrix/matrix_generic.hpp` explicitly; `matrix_vector_op.hpp` does not include it.
- Calls are asynchronous on `stream`; synchronize before reading results.
- In-place aliasing is not tested; use a separate `dst`. See [Types and Memory](../types-and-memory.md#streams-and-warnings).
