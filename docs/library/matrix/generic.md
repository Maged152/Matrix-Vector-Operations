# Matrix Generic Operations

Header: `matrix/matrix_generic.hpp`.

> `matrix_generic.hpp` is **not** included by `matrix_vector_op.hpp`. Include it explicitly when calling matrix `Dot`:

```cpp
#include "matrix/matrix_generic.hpp"
```

Namespace: `qlm`.

## `Dot` (matrix multiplication)

```cpp
template<MemType mem_type>
void Dot(const Matrix<mem_type>& src0,
         const Matrix<mem_type>& src1,
         Matrix<mem_type>& dst,
         cudaStream_t stream = 0);
```

Computes `dst = src0 * src1` for row-major float matrices.

### Shapes

For `src0` of shape `M x K` and `src1` of shape `K x N`:

- `dst` must be allocated as `M x N`.
- The kernel uses `src0.Rows()` (`M`), `src0.Columns()` (`K`), and `src1.Columns()` (`N`) for launch/shape; it does **not** validate that `src0.Columns() == src1.Rows()` or that `dst` dimensions match. Incorrect shapes lead to out-of-bounds reads or incomplete output.
- All three matrices may have independent strides (`src0.Stride()`, `src1.Stride()`, `dst.Stride()`); the kernel uses the strides for all row indexing.

### Algorithm and performance notes

- Uses a tiled CUDA kernel with `TILE_SIZE = 16`.
- Block size: `(16, 16)`; grid: `(ceil(N / 16), ceil(M / 16))`.
- Two `16 x 16` shared-memory tiles load `src0` and `src1` per k-tile, accumulating in a single `float` per thread.
- Launched asynchronously on `stream`; no synchronization and no launch-error check inside `Dot`.
- Explicitly instantiated for `MemType::GPU` and `MemType::UM`.

### Example

```cpp
#include <cuda_runtime.h>
#include "matrix/matrix_generic.hpp"

int main()
{
    const int m = 128, k = 64, n = 32;

    qlm::Matrix<qlm::MemType::GPU> a(m, k), b(k, n), c(m, n);
    a.RandomInit(0.0f, 1.0f);
    b.RandomInit(0.0f, 1.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Dot(a, b, c, stream);
    cudaStreamSynchronize(stream);

    cudaStreamDestroy(stream);
    return 0;
}
```

### Padded-stride example

```cpp
const int M = 5, K = 7, N = 6;
const int stride_a = 9, stride_b = 10, stride_c = 8;

qlm::Matrix<qlm::MemType::UM> a(M, K, stride_a);
qlm::Matrix<qlm::MemType::UM> b(K, N, stride_b);
qlm::Matrix<qlm::MemType::UM> c(M, N, stride_c);

// a.FromCPU / b.FromCPU populate tightly packed host data into padded rows
qlm::Dot(a, b, c, stream);
```

Unit test `Test_Matrix_Dot` covers square and rectangular sizes (`7`, `100`, `512`, `2000`) plus a dedicated padded-stride case (`5x7 * 7x6` with strides `9/10/8`), using SNR/absolute checks.
