# Matrix Image Operations

Header: `matrix/matrix_image.hpp` (included by `matrix_vector_op.hpp`).

Namespace: `qlm`.

## `Conv` (2D convolution / correlation)

```cpp
template<MemType mem_type>
void Conv(const Matrix<mem_type>& input,
          const Matrix<mem_type>& kernel,
          Matrix<mem_type>& output,
          const qlm::ConvMode mode,
          cudaStream_t stream = 0);
```

Computes a 2D filtering of `input` by `kernel`. **The matrix kernel is applied as-is (no flip)**, matching the CPU reference `test::Conv`; this is cross-correlation-style filtering, unlike the 1D vector `Conv`, which reverses the kernel.

### Output shape

For input `R x C` and kernel `kr x kc`, allocate `output` with:

| `ConvMode` | Required output shape |
| --- | --- |
| `FULL` | `(R + kr - 1) x (C + kc - 1)` |
| `SAME` | `R x C` |
| `VALID` | `max(0, R - kr + 1) x max(0, C - kc + 1)` |

The kernel launches over `output.Rows() x output.Columns()` using `output.Stride()` when writing, so allocate the exact output shape before calling.

### Semantics

- `FULL`: output `(r, c)` sums over kernel indices `(kr_i, kc_i)` where `src_r = r + kr_i - (ker_rows - 1)`, `src_c = c + kc_i - (ker_cols - 1)`, ignoring out-of-bounds source pixels (zero padding).
- `SAME`: kernel center aligns at `(ker_rows / 2, ker_cols / 2)`; `src_r = r + kr_i - center_y`, `src_c = c + kc_i - center_x`; out-of-bounds source pixels treated as zero.
- `VALID`: only positions where the full kernel fits inside the input (`src_r = r + kr_i`, `src_c = c + kc_i`).
- `input` and `output` may use padded strides (`Matrix::Stride()`), and `input_stride`/`output_stride` are passed to the kernel. `kernel` is copied from `kernel.Data()` as a contiguous `kr * kc` buffer; use a tightly packed kernel (no padding).

### Constraints, constant memory, and errors

- Byte size `kernel.Rows() * kernel.Columns() * sizeof(float)` must be `<= USED_CONST_MEM_BYTES` (16,384 bytes, up to 4096 floats). Otherwise throws `std::runtime_error("Kernel size exceeds constant memory limit.")`.
- The kernel is copied into the shared module constant-memory symbol `CudaConstMem_ptr` with `cudaMemcpyToSymbol` before launch; failure throws `std::runtime_error(cudaGetErrorString(err))`.
- That copy is not parameterized by `stream` and the symbol is shared with vector `Conv`; avoid concurrent `Conv` launches on different streams.
- Grid/block: `16 x 16` threads per block; grid `ceil(output_cols / 16) x ceil(output_rows / 16)`.
- Kernel launch is asynchronous on `stream`; no launch error check is performed after launch.
- No shape validation (inner dimension etc. does not apply, but `VALID` with kernel larger than input yields zero output dimension; `Matrix` cannot allocate a zero-dimension output and kernels would still use whatever dimensions `output` has). Ensure valid dimensions yourself.
- Explicitly instantiated for `MemType::GPU` and `MemType::UM`.

### Example

```cpp
#include <cuda_runtime.h>
#include "matrix_vector_op.hpp"

int main()
{
    const int rows = 1080, cols = 1920;
    const int krows = 3, kcols = 3;
    const int out_rows = rows + krows - 1; // ConvMode::FULL
    const int out_cols = cols + kcols - 1;

    qlm::Matrix<qlm::MemType::GPU> input(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> kernel(krows, kcols);
    qlm::Matrix<qlm::MemType::GPU> output(out_rows, out_cols);
    input.RandomInit(0.0f, 1.0f);
    kernel.RandomInit(0.0f, 1.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Conv(input, kernel, output, qlm::ConvMode::FULL, stream);
    cudaStreamSynchronize(stream);

    cudaStreamDestroy(stream);
    return 0;
}
```

For `SAME`, allocate `output(rows, cols)`; for `VALID`, allocate `output(rows - krows + 1, cols - kcols + 1)` (assuming kernels are not larger than the input).

Unit test `Test_Matrix_Conv` covers shapes from `16x16` up to `1080x1920`, kernels `3x3` and `7x7`, all three modes, and `[-1, 1]` random values, checking with a 100 dB SNR threshold.
