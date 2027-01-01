# Vector Reductions

`Sum` adds all elements of a vector; `Mean` computes their arithmetic mean; `Dot` computes the inner product of two vectors, `sum(src0[i] * src1[i])`; `Norm` computes a vector norm selected by `Norm_t`; `Min` returns the smallest element of a vector; `Max` returns the largest element; `AbsMin` returns the smallest absolute value; `AbsMax` returns the largest absolute value.

Implementation: [Vector_Sum.cu](../../lib/source/vector/Vector_Sum.cu), [Vector_Mean.cu](../../lib/source/vector/Vector_Mean.cu), [Vector_Dot.cu](../../lib/source/vector/Vector_Dot.cu), [Vector_Norm.cu](../../lib/source/vector/Vector_Norm.cu), [Vector_Min.cu](../../lib/source/vector/Vector_Min.cu), [Vector_Max.cu](../../lib/source/vector/Vector_Max.cu), [Vector_AbsMin.cu](../../lib/source/vector/Vector_AbsMin.cu), [Vector_AbsMax.cu](../../lib/source/vector/Vector_AbsMax.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

template<MemType mem_type>
void Sum(const Vector<mem_type>& src, Array<1, mem_type>& result,
         cudaStream_t stream = 0);

template<MemType mem_type>
void Mean(const Vector<mem_type>& src, Array<1, mem_type>& dst,
          cudaStream_t stream = 0);

template<MemType mem_type>
void Dot(const Vector<mem_type>& src0, const Vector<mem_type>& src1,
         Array<1, mem_type>& dst, cudaStream_t stream = 0);

template<MemType mem_type>
void Norm(const Vector<mem_type>& src, Array<1, mem_type>& dst,
          const Norm_t norm, cudaStream_t stream = 0);

template<MemType mem_type>
void Min(const Vector<mem_type>& src, Array<1, mem_type>& dst,
         cudaStream_t stream = 0);

template<MemType mem_type>
void Max(const Vector<mem_type>& src, Array<1, mem_type>& dst,
         cudaStream_t stream = 0);

template<MemType mem_type>
void AbsMin(const Vector<mem_type>& src, Array<1, mem_type>& dst,
            cudaStream_t stream = 0);

template<MemType mem_type>
void AbsMax(const Vector<mem_type>& src, Array<1, mem_type>& dst,
            cudaStream_t stream = 0);
```

All functions are in namespace `qlm` and return `void`.

## Parameters

| Name | Description |
| --- | --- |
| `src` | Input vector for `Sum`, `Mean`, `Norm`, `Min`, `Max`, `AbsMin`, and `AbsMax`. |
| `src0`, `src1` | Input vectors for `Dot`. |
| `norm` | Norm type from `Norm_t`: `L1_NORM`, `L2_NORM`, or `INF_NORM`. |
| `result` | One-element `Array<1, mem_type>` for `Sum`; the total is added to `result[0]`. |
| `dst` | One-element `Array<1, mem_type>` for `Mean`, `Dot`, `Norm`, `Min`, `Max`, `AbsMin`, and `AbsMax`. `Mean`, `Dot`, `L1_NORM`, and `L2_NORM` zero it before computing the result; `Min` and `AbsMin` initialize it to the highest finite float, and `Max`, `AbsMax`, and `INF_NORM` to the lowest finite float. |
| `stream` | CUDA stream for the kernel launches; default `0`. |

## Norm types

| `Norm_t` | Formula (`x` = input) |
| --- | --- |
| `L1_NORM` | `sum(|x[i]|)` |
| `L2_NORM` | `sqrt(sum(x[i]^2))` |
| `INF_NORM` | `max(|x[i]|)` |

## Example

```cpp
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "matrix_vector_op.hpp"

int main()
{
    const std::vector<float> values{1, 2, 3, 4};
    const std::vector<float> weights{1, 1, 1, 1};
    qlm::Vector<qlm::MemType::GPU> src, other;
    src.FromCPU(values.data(), 4);
    other.FromCPU(weights.data(), 4);

    qlm::Array<1, qlm::MemType::GPU> sum;
    qlm::Array<1, qlm::MemType::GPU> mean;
    qlm::Array<1, qlm::MemType::GPU> dot;
    qlm::Array<1, qlm::MemType::GPU> l1;
    qlm::Array<1, qlm::MemType::GPU> l2;
    qlm::Array<1, qlm::MemType::GPU> linf;
    qlm::Array<1, qlm::MemType::GPU> min;
    qlm::Array<1, qlm::MemType::GPU> max;
    qlm::Array<1, qlm::MemType::GPU> abs_min;
    qlm::Array<1, qlm::MemType::GPU> abs_max;

    qlm::SetMemory(sum.Data(), 1, 0.0f, qlm::MemType::GPU);
    qlm::Sum(src, sum);
    qlm::Mean(src, mean);
    qlm::Dot(src, other, dot);
    qlm::Norm(src, l1, qlm::Norm_t::L1_NORM);
    qlm::Norm(src, l2, qlm::Norm_t::L2_NORM);
    qlm::Norm(src, linf, qlm::Norm_t::INF_NORM);
    qlm::Min(src, min);
    qlm::Max(src, max);
    qlm::AbsMin(src, abs_min);
    qlm::AbsMax(src, abs_max);
    cudaDeviceSynchronize();

    std::printf("sum=%g mean=%g dot=%g l1=%g l2=%g linf=%g min=%g max=%g abs_min=%g abs_max=%g\n",
                sum.Get(0), mean.Get(0), dot.Get(0), l1.Get(0), l2.Get(0), linf.Get(0),
                min.Get(0), max.Get(0), abs_min.Get(0), abs_max.Get(0));
    return 0;
}
```

## Notes

- `Sum` **accumulates** into `result[0]`. Zero it before every call (the example uses `SetMemory`).
- `Dot` uses `min(src0.Length(), src1.Length())` elements and overwrites `dst[0]`.
- `Mean`, `Dot`, `L1_NORM`, and `L2_NORM` zero `dst` themselves before computing the result.
- `Min` and `Max` overwrite `dst[0]` with the smallest / largest element of `src`; `AbsMin` and `AbsMax` do the same using absolute values. Callers do not need to initialize `dst`.
- `L2_NORM` computes `Dot(src, src)` followed by a square root.
- `INF_NORM` uses `AbsMax` internally and returns `max(|src[i]|)`.
- `Mean` divides `Sum(src)` by `src.Length()`; the input must not be empty.
- Results can differ slightly from a CPU loop because floating-point addition order differs.
- Calls are asynchronous on `stream`; synchronize before reading results. See [Types and Memory](../types-and-memory.md#streams-and-warnings) for stream and `SetMemory` warnings.
