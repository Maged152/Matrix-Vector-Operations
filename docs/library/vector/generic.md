# Vector Generic Operations

Headers: `vector/vector_generic.hpp` (via `matrix_vector_op.hpp`).

All functions are templates in namespace `qlm`:

```cpp
template<MemType mem_type>
void Func(const Vector<mem_type>& ..., Vector<mem_type>& dst, cudaStream_t stream = 0);
```

Kernels are launched asynchronously on `stream`; synchronize before reading results. Only `MemType::GPU` and `MemType::UM` are explicitly instantiated in the library.

## Vector-vector elementwise operations

```cpp
template<MemType mem_type>
void Add(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream = 0);

void Sub(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream = 0);
void Mul(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream = 0);
void Div(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream = 0);
```

| Function | Elementwise result |
| --- | --- |
| `Add` | `dst[i] = src0[i] + src1[i]` |
| `Sub` | `dst[i] = src0[i] - src1[i]` |
| `Mul` | `dst[i] = src0[i] * src1[i]` |
| `Div` | `dst[i] = src0[i] / src1[i]` (round-to-nearest `__fdiv_rn`) |

Implementation notes (`VectorProcessor_Elementwise.hpp`):

- Launches 256 threads/block, one element per thread.
- Length is `min(src0.Length(), src1.Length())`.
- Does not validate that `dst.Length() >= length` and does not check for zero `src1[i]` in `Div`; division by zero follows IEEE-754/CUDA fast-math behavior.
- Does not check aliasing (`dst` may not safely alias `src0`/`src1` in-place; use distinct output storage).
- No CUDA launch error is checked inside the function.

```cpp
qlm::Vector<qlm::MemType::GPU> a(n), b(n), c(n);
qlm::Add(a, b, c, stream);
qlm::Sub(a, b, c, stream);
qlm::Mul(a, b, c, stream);
qlm::Div(a, b, c, stream);
cudaStreamSynchronize(stream);
```

## Vector-scalar elementwise operations

The scalar operand is a one-element `qlm::Array<1, mem_type>`:

```cpp
template<MemType mem_type>
void Add(const Vector<mem_type>& in, const Array<1, mem_type>& val, Vector<mem_type>& dst, cudaStream_t stream = 0);

// Same overload shape for Sub, Mul, Div
```

| Function | Result |
| --- | --- |
| `Add(in, val, dst, stream)` | `dst[i] = in[i] + val[0]` |
| `Sub(in, val, dst, stream)` | `dst[i] = in[i] - val[0]` |
| `Mul(in, val, dst, stream)` | `dst[i] = in[i] * val[0]` |
| `Div(in, val, dst, stream)` | `dst[i] = in[i] / val[0]` |

`val.Get(0)` is read on the host in the launcher (synchronous D2H copy for `MemType::GPU`), then the scalar is passed by value into the kernel. The kernel iterates over `in.Length()` elements; ensure `dst.Length() >= in.Length()`.

```cpp
qlm::Array<1, qlm::MemType::UM> factor;
factor.Set(0, 3.0f);
qlm::Mul<qlm::MemType::UM>(src, factor, dst, stream);
cudaStreamSynchronize(stream);
```

## Reductions

### `Sum`

```cpp
template<MemType mem_type>
void Sum(const Vector<mem_type>& src, Array<1, mem_type>& result, cudaStream_t stream = 0);
```

Computes the sum of all elements of `src` and **accumulates it into `result[0]`** using `atomicAdd`. The output is not zeroed inside `Sum`; initialize it first:

```cpp
qlm::Array<1, qlm::MemType::UM> sum;
qlm::SetMemory(sum.Data(), 1, 0.0f, qlm::MemType::UM);
qlm::Sum(src, sum, stream);
cudaStreamSynchronize(stream);
float total = sum.Get(0);
```

- Kernel uses 256-thread blocks, each thread loads up to two elements, performs a shared-memory block reduction, and atomically adds one partial sum per block.
- Accumulation order is non-deterministic across blocks, so floating-point round-off differs from a serial CPU sum; tests compare `Sum` using an SNR threshold of 40 dB.
- For `MemType::UM` result, `SetMemory` zeroes it on the host synchronously; for `MemType::GPU`, `SetMemory` enqueues a zero-fill kernel on the given stream.

### `Mean`

```cpp
template<MemType mem_type>
void Mean(const Vector<mem_type>& src, Array<1, mem_type>& dst, cudaStream_t stream = 0);
```

Computes the arithmetic mean of `src.Length()` elements. Internally it calls `SetMemory(dst.Data(), 1, 0.0f, mem_type, stream)`, then `Sum(src, dst, stream)`, then divides `dst[0]` by `src.Length()` in a single-thread kernel, all on `stream`.

- `src.Length()` must be greater than zero.
- `dst` does not need to be pre-initialized (the function zeroes it).
- Tests compare `Mean` with a 60 dB SNR threshold.

```cpp
qlm::Array<1, qlm::MemType::UM> mean;
qlm::Mean(src, mean, stream);
cudaStreamSynchronize(stream);
float m = mean.Get(0);
```

## Declared but not yet implemented

`vector_generic.hpp` also declares the following functions, but `lib/source` contains no definitions for them yet (linking code that calls them will fail):

- Vector-vector: `Cov`, `Corr`, `Dot`, `Angle`
- Vector unary/reduction: `Mag`, `Unit`, `Var`, `Min`, `Max`, `MinMax`, `Norm`, `ArgMin`, `ArgMax`, `ArgMinMax`, `WeightedSum`
- The `Norm_t` enum (`L1_NORM`, `L2_NORM`, `INF_NORM`) is reserved for `Norm`.

The CPU reference implementations in `tests/reference/include/ref_vector.hpp` declare some of these as well, but only the operations listed under implemented pages have compiled definitions.
