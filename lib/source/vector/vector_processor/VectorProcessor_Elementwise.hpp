#pragma once

#include "matrix_vector_op.hpp"

namespace qlm
{
    // ---- Generic elementwise kernel ----
    template<auto Op>
    __global__ void VectorElementwise_Cuda(const float* in0, const float* in1, float* out, const int length)
    {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            out[tid] = Op(in0[tid], in1[tid]);
        }
    }

    template<auto Op>
    __global__ void VectorElementwise_Cuda(const float* in0, const float* in1, const float* in2, float* out, const int length)
    {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            out[tid] = Op(in0[tid], in1[tid], in2[tid]);
        }
    }

    // ---- Generic vector-scalar elementwise kernel ----
    template<auto Op>
    __global__ void VectorScalarElementwise_Cuda(const float* in, const float val, float* out, const int length)
    {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            out[tid] = Op(in[tid], val);
        }
    }

    // ---- Generic host-side dispatcher ----
    template<MemType mem_type, auto Op>
    static inline void VectorProcessor_Elementwise(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream)
    {
        const int length = std::min(src0.Length(), src1.Length());
        const int num_blocks = (length + qlm::block_size - 1) / qlm::block_size;
        VectorElementwise_Cuda<Op><<<num_blocks, qlm::block_size, 0, stream>>>(src0.Data(), src1.Data(), dst.Data(), length);
    }

    template<MemType mem_type, auto Op>
    static inline void VectorProcessor_Elementwise(const Vector<mem_type>& src0, const Vector<mem_type>& src1, const Vector<mem_type>& src2, Vector<mem_type>& dst, cudaStream_t stream)
    {
        const int length = std::min(std::min(src0.Length(), src1.Length()), src2.Length());
        const int num_blocks = (length + qlm::block_size - 1) / qlm::block_size;
        VectorElementwise_Cuda<Op><<<num_blocks, qlm::block_size, 0, stream>>>(src0.Data(), src1.Data(), src2.Data(), dst.Data(), length);
    }

    // ---- Generic host-side dispatcher (vector-scalar) ----
    template<MemType mem_type, auto Op>
    static inline void VectorProcessor_Elementwise(const Vector<mem_type>& src, const Array<1, mem_type>& val, Vector<mem_type>& dst, cudaStream_t stream)
    {
        const int length = src.Length();
        const int num_blocks = (length + qlm::block_size - 1) / qlm::block_size;
        VectorScalarElementwise_Cuda<Op><<<num_blocks, qlm::block_size, 0, stream>>>(src.Data(), val.Get(0), dst.Data(), length);
    }
}
