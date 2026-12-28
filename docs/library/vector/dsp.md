# Vector DSP Operations

Header: `vector/vector_dsp.hpp` (included by `matrix_vector_op.hpp`).

Namespace: `qlm`.

## `Conv` (1D convolution)

```cpp
template<MemType mem_type>
void Conv(const Vector<mem_type>& input,
          const Vector<mem_type>& kernel,
          Vector<mem_type>& output,
          const qlm::ConvMode mode,
          cudaStream_t stream = 0);
```

Computes a discrete 1D convolution of `input` with `kernel`. The kernel is reversed in the computation (true convolution, not cross-correlation). FULL and SAME use zero-padding outside the input.

### Modes and required output length

Let `n = input.Length()`, `m = kernel.Length()`, and `out_n = output.Length()`:

| `ConvMode` | Required `out_n` | Indexing (for valid output index `idx`) |
| --- | --- | --- |
| `FULL` | `n + m - 1` | `sum_{j=0}^{m-1} input[idx - j] * kernel[j]`, out-of-range input treated as 0. |
| `SAME` | `n` | Centered convolution with `kernel` reversed; out-of-range input treated as 0. For odd `m`, kernel center aligns with the input element. For even `m`, origin uses `m / 2`. |
| `VALID` | `max(0, n - m + 1)` | Kernel fully inside input; no boundary reads. |

You must allocate `output` with the required length before calling. The kernel uses `output.Length()` as the launch length, so a wrong output length silently computes the wrong range.

### Constraints and exceptions

- `kernel.Length() * sizeof(float)` must be `<= USED_CONST_MEM_BYTES` (16,384 bytes, i.e. up to 4096 floats). Otherwise throws `std::runtime_error("Kernel size exceeds constant memory limit.")`.
- `kernel.Length() > input.Length()` throws `std::runtime_error("kernel length must be less than or equal to input length.")`.
- The kernel is copied into the shared module constant-memory symbol `CudaConstMem_ptr` via `cudaMemcpyToSymbol` before launch. A copy failure throws `std::runtime_error(cudaGetErrorString(err))`.
- The copy to constant memory is host-side and not parameterized by `stream`; do not run concurrent `Conv` calls on different streams sharing the same module symbol.
- Kernel launch uses 256 threads/block, grid `ceil(out_n / 256)`, on `stream`. No launch error check is performed after the launch.
- `SAME` selects a shared-memory tiled kernel only when `out_n` is an exact multiple of 256; otherwise it uses the direct kernel.
- `FULL`/`SAME`/`VALID` compute in `float`; no CUDA stream synchronization is performed by `Conv`.

### Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const int input_len = 100000;
    const int kernel_len = 3;
    const int output_len = input_len + kernel_len - 1; // ConvMode::FULL

    qlm::Vector<qlm::MemType::UM> input(input_len);
    qlm::Vector<qlm::MemType::UM> kernel(kernel_len);
    qlm::Vector<qlm::MemType::UM> output(output_len);
    input.RandomInit(-1.0f, 1.0f);
    kernel.RandomInit(-1.0f, 1.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Conv(input, kernel, output, qlm::ConvMode::FULL, stream);
    cudaStreamSynchronize(stream);

    cudaStreamDestroy(stream);
    return 0;
}
```

For `ConvMode::SAME`, allocate `output` with length `input_len`; for `ConvMode::VALID`, with length `input_len - kernel_len + 1` (or 0 when `kernel_len > input_len`, although that case throws as noted above).
