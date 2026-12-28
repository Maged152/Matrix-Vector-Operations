# Vector AI Operations

Header: `vector/vector_ai.hpp` (included by `matrix_vector_op.hpp`).

Namespace: `qlm`.

## `Activation`

```cpp
template<MemType mem_type>
void Activation(const Vector<mem_type>& input,
                Vector<mem_type>& output,
                const qlm::ActivationMode mode,
                cudaStream_t stream = 0);
```

Applies an elementwise activation function to every element of `input` and writes the result to `output[i]`.

- Length used by the kernel is `input.Length()`. Allocate `output` with at least that many elements (usually the same length).
- One thread per element, 256 threads/block, launched asynchronously on `stream`.
- No launch error checking or aliasing validation; prefer distinct input and output buffers.
- Implemented and instantiated for `MemType::GPU` and `MemType::UM`.

### Activation modes

Formulas match `lib/source/vector/vector_processor/VectorProcessor_Activationfunction.hpp`:

| `ActivationMode` | Formula (`x` = input element) |
| --- | --- |
| `STEP` | `x > 0 ? 1.0f : 0.0f` |
| `LINEAR` | `x` |
| `SIGMOID` | `1.0f / (1.0f + expf(-x))` |
| `RELU` | `x > 0 ? x : 0.0f` |
| `TANH` | `tanhf(x)` |
| `LEAKY_RELU` | `x > 0 ? x : 0.01f * x` |
| `SWISH` | `x * sigmoid(x)` |
| `ELU` | `x > 0 ? x : (expf(x) - 1.0f)` |
| `GELU` | `0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x^3)))` (tanh approximation) |

### Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const int n = 1000000;
    qlm::Vector<qlm::MemType::GPU> input(n), output(n);
    input.RandomInit(-10.0f, 10.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Activation(input, output, qlm::ActivationMode::RELU, stream);
    cudaStreamSynchronize(stream);

    // Switch modes by passing another qlm::ActivationMode value:
    qlm::Activation(input, output, qlm::ActivationMode::SIGMOID, stream);
    cudaStreamSynchronize(stream);

    cudaStreamDestroy(stream);
    return 0;
}
```

Unit tests exercise all nine modes across lengths `7` to `2,000,000` and input ranges spanning negative, zero, and positive values (`min` in `{-10, -1, 0}`, `max` in `{1, 10}`), comparing against the CPU reference with a 100 dB SNR threshold. See [tests/unit-tests.md](../../tests/unit-tests.md).
