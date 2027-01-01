# Element-wise Vector Operations

`Add`, `Sub`, `Mul`, and `Div` compute element-wise results for two vectors, `dst[i] = src0[i] op src1[i]`, or one vector and a scalar, `dst[i] = in[i] op val[0]`. `FMAdd` computes a fused multiply-add of three vectors, `dst[i] = src0[i] * src1[i] + src2[i]`. `Min` and `Max` compute element-wise minimum and maximum for two vectors, `min(src0[i], src1[i])` / `max(src0[i], src1[i])`; `AbsMin` and `AbsMax` compute the minimum and maximum of the absolute values, `min(|src0[i]|, |src1[i]|)` / `max(|src0[i]|, |src1[i]|)`.

Implementation: [Vector_Add.cu](../../lib/source/vector/Vector_Add.cu), [Vector_Sub.cu](../../lib/source/vector/Vector_Sub.cu), [Vector_Mul.cu](../../lib/source/vector/Vector_Mul.cu), [Vector_Div.cu](../../lib/source/vector/Vector_Div.cu), [Vector_FMAdd.cu](../../lib/source/vector/Vector_FMAdd.cu), [Vector_MinElementwise.cu](../../lib/source/vector/Vector_MinElementwise.cu), [Vector_MaxElementwise.cu](../../lib/source/vector/Vector_MaxElementwise.cu), [Vector_AbsMinElementwise.cu](../../lib/source/vector/Vector_AbsMinElementwise.cu), [Vector_AbsMaxElementwise.cu](../../lib/source/vector/Vector_AbsMaxElementwise.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

template<MemType mem_type>
void Add(const Vector<mem_type>& src0, const Vector<mem_type>& src1,
         Vector<mem_type>& dst, cudaStream_t stream = 0);

template<MemType mem_type>
void Add(const Vector<mem_type>& in, const Array<1, mem_type>& val,
         Vector<mem_type>& dst, cudaStream_t stream = 0);

template<MemType mem_type>
void FMAdd(const Vector<mem_type>& src0, const Vector<mem_type>& src1,
           const Vector<mem_type>& src2, Vector<mem_type>& dst,
           cudaStream_t stream = 0);

template<MemType mem_type>
void Min(const Vector<mem_type>& src0, const Vector<mem_type>& src1,
         Vector<mem_type>& dst, cudaStream_t stream = 0);
```

`Sub`, `Mul`, and `Div` have the same two overloads as `Add`; `Min`, `Max`, `AbsMin`, and `AbsMax` have the vector-vector overload shown for `Min`. All are in namespace `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `src0`, `src1` | Input vectors for the vector-vector and `FMAdd` overloads. |
| `src2` | Third input vector for `FMAdd`; the addend. |
| `in` | Input vector for the scalar overload. |
| `val` | One-element `Array<1, mem_type>` holding the scalar. |
| `dst` | Output vector; must have at least the computed length. |
| `stream` | CUDA stream for the kernel launch; default `0`. |

## Example

```cpp
#include <cuda_runtime.h>
#include <vector>
#include "matrix_vector_op.hpp"

int main()
{
    const std::vector<float> x{1, 2, 3, 4};
    const std::vector<float> y{10, 20, 30, 40};
    const std::vector<float> z{1, 1, 1, 1};

    qlm::Vector<qlm::MemType::GPU> a, b, c, d(4);
    a.FromCPU(x.data(), 4);
    b.FromCPU(y.data(), 4);
    c.FromCPU(z.data(), 4);

    qlm::Add(a, b, d);          // d = a + b = {11, 22, 33, 44}
    cudaDeviceSynchronize();

    qlm::FMAdd(a, b, c, d);     // d = a * b + c
    cudaDeviceSynchronize();

    qlm::Array<1, qlm::MemType::GPU> factor;
    factor.Set(0, 2.0f);
    qlm::Mul(d, factor, a);     // a = d * 2
    cudaDeviceSynchronize();

    std::vector<float> out(4);
    a.ToCPU(out.data(), 4);
    return 0;
}
```

## Notes

- Vector-vector operations use `min(src0.Length(), src1.Length())` elements; `FMAdd` uses `min(src0.Length(), src1.Length(), src2.Length())`; scalar operations use `in.Length()`.
- `FMAdd` uses a single-rounding fused multiply-add (`__fmaf_rn`) on the GPU and `std::fma` in the CPU reference, so results can differ slightly from separate `Mul` followed by `Add`.
- `Min` and `Max` return exact element-wise minima / maxima; `AbsMin` and `AbsMax` compare absolute values and therefore always produce non-negative results.
- Element-wise `Min`/`Max`/`AbsMin`/`AbsMax` are distinct from the whole-vector reductions of the same names in [Reductions](reductions.md), which take a one-element `Array<1>` destination.
- `dst` is not size-checked. Allocate it with at least the computed length.
- `Div` does not check for a zero divisor.
- The scalar overload reads `val[0]` on the host; see the `UM` scalar warning in [Types and Memory](../types-and-memory.md#streams-and-warnings).
- Calls are asynchronous on `stream`; synchronize before reading results. In-place aliasing is not tested; use separate buffers.
