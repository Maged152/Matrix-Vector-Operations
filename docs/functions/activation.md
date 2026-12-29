# Activation

`Activation` applies an element-wise activation function to every value in a vector or matrix.

Implementation: [Vector_Activation.cu](../../lib/source/vector/Vector_Activation.cu), [Matrix_Activation.cu](../../lib/source/matrix/Matrix_Activation.cu)

Supported memory: `MemType::GPU` and `MemType::UM` only ([details](../types-and-memory.md)).

## API

```cpp
#include "matrix_vector_op.hpp"

// Vector
template<MemType mem_type>
void Activation(const Vector<mem_type>& input, Vector<mem_type>& output,
                const ActivationMode mode, cudaStream_t stream = 0);

// Matrix
template<MemType mem_type>
void Activation(const Matrix<mem_type>& input, Matrix<mem_type>& output,
                const ActivationMode mode, cudaStream_t stream = 0);
```

Namespace: `qlm`.

## Parameters

| Name | Description |
| --- | --- |
| `input` | Input vector or matrix. |
| `output` | Output vector or matrix; for matrices it must have the same rows and columns as `input`. |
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
    // Vector
    const std::vector<float> values{-1.0f, 0.0f, 1.0f, 2.0f};
    qlm::Vector<qlm::MemType::GPU> input, output(4);
    input.FromCPU(values.data(), 4);

    qlm::Activation(input, output, qlm::ActivationMode::RELU);
    cudaDeviceSynchronize();

    std::vector<float> result(4);
    output.ToCPU(result.data(), 4); // {0, 0, 1, 2}

    // Matrix
    const float matrix_values[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    qlm::Matrix<qlm::MemType::GPU> matrix_input, matrix_output(2, 2);
    matrix_input.FromCPU(matrix_values, 2, 2);

    qlm::Activation(matrix_input, matrix_output, qlm::ActivationMode::RELU);
    cudaDeviceSynchronize();

    float matrix_result[4];
    matrix_output.ToCPU(matrix_result, 2, 2); // {0, 0, 1, 2}
    return 0;
}
```

## Notes

- Vector activation writes `input.Length()` elements; `output` is not size-checked.
- Matrix activation requires `output` to have the same rows and columns as `input`; it throws `std::invalid_argument` otherwise.
- Matrices may use padded strides (`Matrix::Stride()`); input and output strides are honored independently.
- Calls are asynchronous on `stream`; synchronize before reading results.
- In-place aliasing is not tested; use separate buffers. See [Types and Memory](../types-and-memory.md#streams-and-warnings).
