# Element-wise Matrix Operations

`Add`, `Sub`, `Mul`, and `Div` compute element-wise results for two matrices, `dst[r, c] = src0[r, c] op src1[r, c]`, or one matrix and a scalar, `dst[r, c] = in[r, c] op val[0]`.

Implementation: [Matrix_Add.cu](../../lib/source/matrix/Matrix_Add.cu), [Matrix_Sub.cu](../../lib/source/matrix/Matrix_Sub.cu), [Matrix_Mul.cu](../../lib/source/matrix/Matrix_Mul.cu), [Matrix_Div.cu](../../lib/source/matrix/Matrix_Div.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

template<MemType mem_type>
void Add(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1,
         Matrix<mem_type>& dst, cudaStream_t stream = 0);

template<MemType mem_type>
void Add(const Matrix<mem_type>& in, const Array<1, mem_type>& val,
         Matrix<mem_type>& dst, cudaStream_t stream = 0);
```

`Sub`, `Mul`, and `Div` have the same two overloads. All are in namespace `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `src0`, `src1` | Input matrices for the matrix-matrix overload; must have the same rows and columns as `dst`. |
| `in` | Input matrix for the scalar overload; must have the same rows and columns as `dst`. |
| `val` | One-element `Array<1, mem_type>` holding the scalar. |
| `dst` | Output matrix; shape must match the input matrix shape. |
| `stream` | CUDA stream for the kernel launch; default `0`. |

## Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const float a[4] = {1, 2, 3, 4};
    const float b[4] = {5, 6, 7, 8};

    qlm::Matrix<qlm::MemType::GPU> x, y, z(2, 2);
    x.FromCPU(a, 2, 2);
    y.FromCPU(b, 2, 2);

    qlm::Add(x, y, z);          // z = {{6, 8}, {10, 12}}
    cudaDeviceSynchronize();

    qlm::Array<1, qlm::MemType::GPU> factor;
    factor.Set(0, 2.0f);
    qlm::Mul(z, factor, x);     // x = z * 2
    cudaDeviceSynchronize();

    float out[4];
    x.ToCPU(out, 2, 2);         // {12, 16, 20, 24}
    return 0;
}
```

## Notes

- Matrix-matrix operations throw `std::invalid_argument` if `src0`, `src1`, and `dst` do not have the same shape.
- Scalar operations throw `std::invalid_argument` if `dst` does not have the same shape as `in`.
- Matrices may use padded strides (`Matrix::Stride()`); each input and output stride is honored independently.
- `Div` does not check for a zero divisor.
- The scalar overload reads `val[0]` on the host; see the `UM` scalar warning in [Types and Memory](../types-and-memory.md#streams-and-warnings).
- Calls are asynchronous on `stream`; synchronize before reading results. In-place aliasing is not tested; use separate buffers.
