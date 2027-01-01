#pragma once

#include <cuda_runtime.h>

namespace qlm
{
    // Block dimensions
    constexpr int block_x_size = 16;
    constexpr int block_y_size = 16;
    constexpr int block_size = block_x_size * block_y_size;

#if defined(__CUDACC__)
    // ---- Element-wise operation functors ----
    __device__ __forceinline__ float OpAdd(float a, float b) { return a + b; }
    __device__ __forceinline__ float OpSub(float a, float b) { return a - b; }
    __device__ __forceinline__ float OpMul(float a, float b) { return a * b; }
    __device__ __forceinline__ float OpDiv(float a, float b) { return __fdiv_rn(a, b); }
    __device__ __forceinline__ float OpFMAdd(float a, float b, float c) { return __fmaf_rn(a, b, c); }
    __device__ __forceinline__ float OpMax(float a, float b) { return fmaxf(a, b); }
    __device__ __forceinline__ float OpMin(float a, float b) { return fminf(a, b); }
    __device__ __forceinline__ float OpAbs(const float input) { return fabsf(input); }
    __device__ __forceinline__ float OpAbsMin(float a, float b) { return fminf(fabsf(a), fabsf(b)); }
    __device__ __forceinline__ float OpAbsMax(float a, float b) { return fmaxf(fabsf(a), fabsf(b)); }

    // ---- Activation operation functors ----
    __device__ __forceinline__ float OpStep(const float input) { return input > 0.0f ? 1.0f : 0.0f; }
    __device__ __forceinline__ float OpLinear(const float input) { return input; }
    __device__ __forceinline__ float OpSigmoid(const float input) { return 1.0f / (1.0f + expf(-input)); }
    __device__ __forceinline__ float OpReLU(const float input) { return input > 0.0f ? input : 0.0f; }
    __device__ __forceinline__ float OpTanh(const float input) { return tanhf(input); }
    __device__ __forceinline__ float OpLeakyReLU(const float input) { return input > 0.0f ? input : 0.01f * input; }
    __device__ __forceinline__ float OpSwish(const float input) { return input * OpSigmoid(input); }
    __device__ __forceinline__ float OpELU(const float input) { return input > 0.0f ? input : (expf(input) - 1.0f); }
    __device__ __forceinline__ float OpGELU(const float input)
    {
        const float c = 0.7978845608f; // sqrt(2/pi)
        return 0.5f * input * (1.0f + tanhf(c * (input + 0.044715f * input * input * input)));
    }
#endif
}
