#pragma once

#include "matrix_vector_op.hpp"

namespace qlm
{
    // ---- Activation operation functors ----
    __device__ __forceinline__ float OpStep(const float input) { return input > 0.0f ? 1.0f : 0.0f; };
    __device__ __forceinline__ float OpLinear(const float input) { return input; };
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


    // ---- Generic Activation kernel ----
    template<auto Op>
    __global__ void VectorActivation_Cuda(const float* in, float* out, const int length)
    {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            out[tid] = Op(in[tid]);
        }
    }

    
    // ---- Generic host-side activation function ----
    template<MemType mem_type, auto Op>
    static inline void VectorProcessor_Activation(const Vector<mem_type>& src, Vector<mem_type>& dst, cudaStream_t stream)
    {
        const int length = src.Length();

        if constexpr (mem_type == MemType::UM)
        {
            src.PrefetchToGPU();
            dst.PrefetchToGPU();
        }

        const int block_size = 256;
        const int num_blocks = (length + block_size - 1) / block_size;
        VectorActivation_Cuda<Op><<<num_blocks, block_size, 0, stream>>>(src.Data(), dst.Data(), length);
        cudaDeviceSynchronize();
    }
}