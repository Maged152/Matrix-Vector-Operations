# Matrix Convolution

`Conv` applies a 2D kernel to a matrix. **The matrix kernel is applied as-is (not flipped)**, unlike [vector Convolution](vector-conv.md): each output applies `sum input[r + kr, c + kc] * kernel[kr, kc]` over kernel indices, with mode-dependent alignment and zero padding.

Implementation: [Matrix_Conv.cu](../../lib/source/matrix/Matrix_Conv.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

template<MemType mem_type>
void Conv(const Matrix<mem_type>& input, const Matrix<mem_type>& kernel,
          Matrix<mem_type>& output, const ConvMode mode,
          cudaStream_t stream = 0);
```

Namespace: `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `input` | Input matrix, shape `R x C`. |
| `kernel` | Kernel matrix, shape `kr x kc`; must be contiguous (no row padding). |
| `output` | Pre-allocated output matrix; shape depends on `mode`. |
| `mode` | `ConvMode::FULL`, `ConvMode::SAME`, or `ConvMode::VALID`. |
| `stream` | CUDA stream for the kernel launch; default `0`. |

## Output shape

| Mode | Required output shape |
| --- | --- |
| `FULL` | `(R + kr - 1) x (C + kc - 1)` |
| `SAME` | `R x C` |
| `VALID` | `(R - kr + 1) x (C - kc + 1)` |

For `VALID`, the kernel must fit inside the input (both output dimensions at least 1).

## Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const float image[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const float kernel[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0}; // identity

    qlm::Matrix<qlm::MemType::GPU> input, k, output(3, 3);
    input.FromCPU(image, 3, 3);
    k.FromCPU(kernel, 3, 3);

    qlm::Conv(input, k, output, qlm::ConvMode::SAME);
    cudaDeviceSynchronize();

    float out[9];
    output.ToCPU(out, 3, 3); // same as image
    return 0;
}
```

## Notes

- The kernel is **not flipped**, opposite to [vector Conv](vector-conv.md).
- The kernel must be contiguous (no row padding) and is used as `kr * kc` floats.
- Kernel size must be at most 4096 floats total (16 KiB) or `Conv` throws `std::runtime_error`.
- Allocate `output` with the exact shape from the table; shape is not validated.
- `input` and `output` may use padded strides.
- `Conv` uses a shared kernel buffer; do not run `Conv` calls concurrently on different streams.
- Calls are asynchronous on `stream`; synchronize before reading results. See [Types and Memory](../types-and-memory.md#streams-and-warnings).
