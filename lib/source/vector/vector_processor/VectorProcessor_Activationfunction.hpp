#pragma once

#include "matrix_vector_op.hpp"

namespace qlm
{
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
        const int num_blocks = (length + qlm::block_size - 1) / qlm::block_size;
        VectorActivation_Cuda<Op><<<num_blocks, qlm::block_size, 0, stream>>>(src.Data(), dst.Data(), length);
    }
}
