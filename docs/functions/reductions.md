# Vector Reductions

`Sum` adds all elements of a vector; `Mean` computes their arithmetic mean; `Dot` computes the inner product of two vectors, `sum(src0[i] * src1[i])`.

Implementation: [Vector_Sum.cu](../../lib/source/vector/Vector_Sum.cu), [Vector_Mean.cu](../../lib/source/vector/Vector_Mean.cu), [Vector_Dot.cu](../../lib/source/vector/Vector_Dot.cu)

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
```

All functions are in namespace `qlm` and return `void`.

## Parameters

| Name | Description |
| --- | --- |
| `src` | Input vector for `Sum` and `Mean`. |
| `src0`, `src1` | Input vectors for `Dot`. |
| `result` | One-element `Array<1, mem_type>` for `Sum`; the total is added to `result[0]`. |
| `dst` | One-element `Array<1, mem_type>` for `Mean` and `Dot`; both zero it before computing the result. |
| `stream` | CUDA stream for the kernel launches; default `0`. |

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

    qlm::SetMemory(sum.Data(), 1, 0.0f, qlm::MemType::GPU);
    qlm::Sum(src, sum);
    qlm::Mean(src, mean);
    qlm::Dot(src, other, dot);
    cudaDeviceSynchronize();

    std::printf("sum=%g mean=%g dot=%g\n", sum.Get(0), mean.Get(0), dot.Get(0));
    return 0;
}
```

## Notes

- `Sum` **accumulates** into `result[0]`. Zero it before every call (the example uses `SetMemory`).
- `Dot` uses `min(src0.Length(), src1.Length())` elements and overwrites `dst[0]`.
- `Mean` and `Dot` zero `dst` themselves before computing the result.
- `Mean` divides `Sum(src)` by `src.Length()`; the input must not be empty.
- Results can differ slightly from a CPU loop because floating-point addition order differs.
- Calls are asynchronous on `stream`; synchronize before reading results. See [Types and Memory](../types-and-memory.md#streams-and-warnings) for stream and `SetMemory` warnings.
