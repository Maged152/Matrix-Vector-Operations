# Vector Convolution

`Conv` computes a 1D discrete convolution of `input` and `kernel`. The kernel is flipped (true convolution): for output index `i`, the kernel is multiplied in reverse order, `sum_j input[i - j] * kernel[j]`, with zero padding outside the input where needed.

Implementation: [Vector_Conv.cu](../../lib/source/vector/Vector_Conv.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

template<MemType mem_type>
void Conv(const Vector<mem_type>& input, const Vector<mem_type>& kernel,
          Vector<mem_type>& output, const ConvMode mode,
          cudaStream_t stream = 0);
```

Namespace: `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `input` | 1D input vector of length `n`. |
| `kernel` | 1D kernel vector of length `m`. |
| `output` | Pre-allocated output vector; length depends on `mode`. |
| `mode` | `ConvMode::FULL`, `ConvMode::SAME`, or `ConvMode::VALID`. |
| `stream` | CUDA stream for the kernel launch; default `0`. |

## Output length

| Mode | Required `output.Length()` |
| --- | --- |
| `FULL` | `n + m - 1` |
| `SAME` | `n` |
| `VALID` | `max(0, n - m + 1)` |

## Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const float x[4] = {1, 2, 3, 4};
    const float k[3] = {1, 0, -1};

    qlm::Vector<qlm::MemType::GPU> input, kernel, output(6); // FULL: 4 + 3 - 1
    input.FromCPU(x, 4);
    kernel.FromCPU(k, 3);

    qlm::Conv(input, kernel, output, qlm::ConvMode::FULL);
    cudaDeviceSynchronize();
    return 0;
}
```

## Notes

- The kernel is **flipped**. [Matrix Conv](matrix-conv.md) does **not** flip its kernel.
- Allocate `output` with the exact length from the table; output size is not checked.
- `kernel.Length()` must not exceed `input.Length()` (throws `std::runtime_error`).
- Kernel size must be at most 4096 floats (16 KiB) or `Conv` throws `std::runtime_error`.
- `Conv` uses a shared kernel buffer; do not run `Conv` calls concurrently on different streams.
- Calls are asynchronous on `stream`; synchronize before reading results. See [Types and Memory](../types-and-memory.md#streams-and-warnings).
