# Activation

`Activation` applies an element-wise activation function to every value in a vector.

Implementation: [Vector_Activation.cu](../../lib/source/vector/Vector_Activation.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

template<MemType mem_type>
void Activation(const Vector<mem_type>& input, Vector<mem_type>& output,
                const ActivationMode mode, cudaStream_t stream = 0);
```

Namespace: `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `input` | Input vector. |
| `output` | Output vector; `Activation` writes `input.Length()` elements. |
| `mode` | Activation function from `ActivationMode`. |
| `stream` | CUDA stream for the kernel launch; default `0`. |

## Modes

| `ActivationMode` | Formula (`x` = input) |
| --- | --- |
| `STEP` | `x > 0 ? 1 : 0` |
| `LINEAR` | `x` |
| `SIGMOID` | `1 / (1 + exp(-x))` |
| `RELU` | `x > 0 ? x : 0` |
| `TANH` | `tanh(x)` |
| `LEAKY_RELU` | `x > 0 ? x : 0.01 * x` |
| `SWISH` | `x * sigmoid(x)` |
| `ELU` | `x > 0 ? x : exp(x) - 1` |
| `GELU` | `0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))` |

## Example

```cpp
#include <cuda_runtime.h>
#include <vector>
#include "matrix_vector_op.hpp"

int main()
{
    const std::vector<float> values{-1.0f, 0.0f, 1.0f, 2.0f};
    qlm::Vector<qlm::MemType::GPU> input, output(4);
    input.FromCPU(values.data(), 4);

    qlm::Activation(input, output, qlm::ActivationMode::RELU);
    cudaDeviceSynchronize();

    std::vector<float> result(4);
    output.ToCPU(result.data(), 4); // {0, 0, 1, 2}
    return 0;
}
```

## Notes

- Writes `input.Length()` elements; `output` is not size-checked.
- Calls are asynchronous on `stream`; synchronize before reading results.
- In-place aliasing is not tested; use separate buffers. See [Types and Memory](../types-and-memory.md#streams-and-warnings).
