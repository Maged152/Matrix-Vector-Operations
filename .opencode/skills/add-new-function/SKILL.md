---
name: Adding a New Function
description: Use when adding a new operation to the MVOp library, including its CUDA kernel and stream-based dispatcher, CPU reference implementation, and GoogleTest unit tests.
---

# Skill: Adding a New Function with Tests and Reference

## Overview

This skill describes how to add a new function to the Matrix-Vector-Operations (MVOp) library, following the established patterns for CUDA kernels, reference implementations, and unit tests. Use this as a checklist whenever implementing a new operation.

---

## Architecture Overview

The library is organized into **3 layers** that must all be kept in sync:

```
┌─────────────────────────────────────────────────────────┐
│ 1. Library (CUDA implementation)                       │
│    lib/source/vector/Vector_<Op>.cu                    │
│    lib/source/vector/vector_processor/*.hpp            │
│    lib/include/vector/vector_*.hpp  (declarations)     │
├─────────────────────────────────────────────────────────┤
│ 2. Reference (CPU test oracle)                         │
│    tests/reference/include/ref_vector.hpp  (declarations)│
│    tests/reference/source/vector/ref_vector_op.cpp     │
├─────────────────────────────────────────────────────────┤
│ 3. Unit Tests (GoogleTest)                             │
│    tests/unit_tests/source/vector/Test_Vector_<Op>.cpp │
└─────────────────────────────────────────────────────────┘
```

---

## Step 1: Add the Declaration (Header)

**File:** `lib/include/vector/vector_generic.hpp` (or `vector_ai.hpp`, `vector_dsp.hpp` depending on the domain)

Add the function template declaration in the `qlm` namespace:

```cpp
// vector-vector operation
template<MemType mem_type>
void OpName(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream = 0);
```

For vector-scalar operations, the second parameter is `const Array<1, mem_type>&`:

```cpp
template<MemType mem_type>
void OpName(const Vector<mem_type>& in, const Array<1, mem_type>& val, Vector<mem_type>& dst, cudaStream_t stream = 0);
```

---

## Step 2: Add the Kernel and Dispatcher (Vector Processor)

**File:** `lib/source/vector/vector_processor/VectorProcessor_<Domain>.hpp`

### 2a. Operation Functor

Add a `__device__ __forceinline__` functor for the operation:

```cpp
__device__ __forceinline__ float OpName(float a, float b) { return a <operation> b; }
```

### 2b. Kernel (if a new kernel shape is needed)

Reuse an existing kernel if possible. For elementwise operations, `VectorElementwise_Cuda` already exists. For new kernel shapes, add a generic kernel:

```cpp
template<auto Op>
__global__ void VectorOpName_Cuda(const float* in0, const float* in1, float* out, const int length)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < length)
    {
        out[tid] = Op(in0[tid], in1[tid]);
    }
}
```

### 2c. Host-Side Dispatcher

Add a `VectorProcessor_<Name>` function that:
1. Computes the length
2. Launches the kernel on the supplied `cudaStream_t` with `block_size = 256`
3. Does **not** call `PrefetchToGPU()` or `cudaDeviceSynchronize()`; operations are asynchronous and the caller synchronizes the stream

```cpp
template<MemType mem_type, auto Op>
static inline void VectorProcessor_OpName(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream)
{
    const int length = std::min(src0.Length(), src1.Length());
    const int block_size = 256;
    const int num_blocks = (length + block_size - 1) / block_size;
    VectorOpName_Cuda<Op><<<num_blocks, block_size, 0, stream>>>(src0.Data(), src1.Data(), dst.Data(), length);
}
```

---

## Step 3: Implement the Library Function

**File:** `lib/source/vector/Vector_<Op>.cu`

Create a new `.cu` file (or add to an existing one) that:
1. Includes the vector processor header
2. Implements the template function
3. Provides **explicit template instantiations** for `GPU` and `UM`

```cpp
#include "vector_processor/VectorProcessor_Elementwise.hpp"

namespace qlm
{
    template<MemType mem_type>
    void OpName(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream)
    {
        VectorProcessor_Elementwise<mem_type, OpName>(src0, src1, dst, stream);
    }

    template void OpName<MemType::GPU>(const Vector<MemType::GPU>&, const Vector<MemType::GPU>&, Vector<MemType::GPU>&, cudaStream_t);
    template void OpName<MemType::UM>(const Vector<MemType::UM>&, const Vector<MemType::UM>&, Vector<MemType::UM>&, cudaStream_t);
}
```

> **Note:** CMake auto-globs `*.cu` files in `lib/source/`, so **no CMake changes are needed**.

---

## Step 4: Add the Reference Implementation

### 4a. Declaration

**File:** `tests/reference/include/ref_vector.hpp`

```cpp
template<qlm::MemType mem_type>
void OpName(const qlm::Vector<mem_type>& src0, const qlm::Vector<mem_type>& src1, qlm::Vector<mem_type>& dst);
```

### 4b. Implementation

**File:** `tests/reference/source/vector/ref_vector_op.cpp`

```cpp
template<qlm::MemType mem_type>
void test::OpName(const qlm::Vector<mem_type>& src0, const qlm::Vector<mem_type>& src1, qlm::Vector<mem_type>& dst)
{
    const int len = std::min(src0.Length(), src1.Length());
    for (int l = 0; l < len; l++)
    {
        const float res = src0.Get(l) <op> src1.Get(l);
        dst.Set(l, res);
    }
}

template void test::OpName<qlm::MemType::CPU>(const VectorCPU&, const VectorCPU&, VectorCPU&);
template void test::OpName<qlm::MemType::UM>(const VectorUM&, const VectorUM&, VectorUM&);
```

> **Note:** The reference uses `float` for scalar values (e.g., `const float& val` for vector-scalar ops) and must provide explicit instantiations for `CPU` and `UM`.

---

## Step 5: Write the Unit Test

**File:** `tests/unit_tests/source/vector/Test_Vector_<Op>.cpp`

Follow this template:

```cpp
#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

// Define the test parameters types
struct VectorOpName : ::testing::TestWithParam<std::tuple<
    int,   // length
    float, // min value
    float  // max value
    >>
{};

// Define a parameterized test case
TEST_P(VectorOpName, Test_VectorOpName)
{
    constexpr float threshold = 0.0f;
    auto& [length, min_val, max_val] = GetParam();

    test::PrintParameter(length, "length");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // input vectors
    qlm::Vector<qlm::MemType::UM> src1{ length };
    qlm::Vector<qlm::MemType::UM> src2{ length };

    // output vectors
    qlm::Vector<qlm::MemType::UM> dst_cpu{ length };
    qlm::Vector<qlm::MemType::UM> dst_gpu{ length };

    // random initialization
    src1.RandomInit(min_val, max_val);
    src2.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // run cpu code
    timer_cpu.Start();
    test::OpName(src1, src2, dst_cpu);
    timer_cpu.End();

    // run gpu code
    timer_gpu.Start();
    qlm::OpName(src1, src2, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    test::PrintTime(timer_cpu, timer_gpu);

    // compare the results
    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_VectorOpName, VectorOpName,
    ::testing::Combine(
        ::testing::Values(7, 100, 5000, 20000, 200000, 2000000),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f)
    ));
```

> **Note:** CMake auto-globs `*.cpp` files in `tests/unit_tests/source/`, so **no CMake changes are needed**.

> **Stream convention:** Tests own the stream lifecycle. Create a stream, pass it to the `qlm::` call, call `cudaStreamSynchronize(stream)` before `timer_gpu.End()`, compare results, then call `cudaStreamDestroy(stream)`.

---

## Step 6: Build and Test

Run these from the repository root in PowerShell.

### 6a. Reconfigure CMake (only needed when adding new files)

```powershell
cmake --preset cuda_release
```

### 6b. Build the test target

```powershell
cmake --build build/cuda_release --config Release --target Test_Vector_<OpName>
```

### 6c. Run the test

```powershell
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_<OpName>.exe --gtest_brief=1
```

### 6d. Run a specific test case

List the exact names first:

```powershell
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_<OpName>.exe --gtest_list_tests
```

Then filter by suite/test name or parameter index:

```powershell
.\build\cuda_release\tests\unit_tests\Release\Test_Vector_<OpName>.exe --gtest_filter="Test_VectorOpName/VectorOpName.Test_VectorOpName/0"
```

### 6e. Run all unit tests via CTest

```powershell
ctest --test-dir build/cuda_release -C Release --output-on-failure
```

> **Note:** This project uses the Visual Studio generator, so `--config Release` is required when building and binaries are placed under `tests/unit_tests/Release/`. Rebuild `MVOp` (or the test target) after changing anything in `lib/` so the test executable relinks against the updated library.

---

## Checklist

- [ ] **Header declaration** added to `lib/include/vector/vector_*.hpp` with `cudaStream_t stream = 0`
- [ ] **Operation functor** added to the vector processor header
- [ ] **Kernel** added (or reused) in the vector processor header
- [ ] **Host dispatcher** added in the vector processor header, launching on the supplied stream with no library-side sync/prefetch
- [ ] **Library implementation** in `lib/source/vector/Vector_<Op>.cu` with explicit instantiations for `GPU` and `UM` (including `cudaStream_t`)
- [ ] **Reference declaration** in `tests/reference/include/ref_vector.hpp`
- [ ] **Reference implementation** in `tests/reference/source/vector/ref_vector_op.cpp` with explicit instantiations for `CPU` and `UM`
- [ ] **Unit test** in `tests/unit_tests/source/vector/Test_Vector_<Op>.cpp`, creating/passing/synchronizing/destroying its stream
- [ ] **Build** succeeds: `cmake --build build/cuda_release --config Release --target Test_Vector_<OpName>`
- [ ] **All tests pass**: `.\build\cuda_release\tests\unit_tests\Release\Test_Vector_<OpName>.exe --gtest_brief=1`

---

## Common Pitfalls

1. **Missing explicit template instantiation** — The library and reference are compiled as separate translation units. Forgetting the explicit instantiation causes linker errors. Keep the `cudaStream_t` parameter in both the template definition and the explicit instantiations.

2. **No library-side prefetch or synchronization** — Vector operations launch asynchronously on the supplied stream. Do not add `PrefetchToGPU()` calls or `cudaDeviceSynchronize()` inside dispatchers; the caller or test is responsible for synchronizing the stream before reading results.

3. **Division by zero and fast-math precision** — For `Div`, ensure test value ranges are positive (e.g., `min_val > 0`) and that every min value is less than every max value in `::testing::Combine` (it cross-multiplies all values). Because `--use_fast_math` makes `/` approximate, use `__fdiv_rn(a, b)` (as `OpDiv` does) when a test requires bit-exact CPU comparison with `threshold = 0.0f`, or compare with SNR/tolerance instead.

4. **Accumulating results** — Operations such as `Sum` accumulate into the existing destination value. Initialize it first with `qlm::SetMemory(result.Data(), 1, 0.0f, mem_type, stream)` (explicit `MemType` and stream) before calling the operation.

5. **Stale CMake cache** — After adding new `.cu` or `.cpp` files, re-run `cmake --preset cuda_release` to regenerate the build files.

6. **Naming conventions** — Use `Vector_<Op>.cu` for library files, `Test_Vector_<Op>.cpp` for tests, and `ref_vector_<domain>.cpp` for references.