#include "matrix_vector_op.hpp"

namespace qlm
{
    __global__ void VectorNormL1_Cuda(const float* in, const int length, float* result)
    {
        const int tid = threadIdx.x;
        const int gid = blockIdx.x * blockDim.x * 2 + tid;

        __shared__ float partial_sum[qlm::block_size];

        // Load elements & do first add of reduction
        const float first_element = (gid < length) ? fabsf(in[gid]) : 0.0f;
        const float second_element = (gid + blockDim.x < length) ? fabsf(in[gid + blockDim.x]) : 0.0f;
        partial_sum[tid] = first_element + second_element;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                partial_sum[tid] += partial_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            atomicAdd(result, partial_sum[0]);
        }
    }

    __global__ void VectorNormSqrt_Cuda(float* result)
    {
        result[0] = sqrtf(result[0]);
    }

    template<MemType mem_type>
    void Norm(const Vector<mem_type>& src, Array<1, mem_type>& dst, const Norm_t norm, cudaStream_t stream)
    {
        if (norm == Norm_t::L1_NORM)
        {
            qlm::SetMemory(dst.Data(), 1, 0.0f, mem_type, stream);
            const int length = src.Length();
            const int num_blocks = (length + (qlm::block_size * 2) - 1) / (qlm::block_size * 2);
            VectorNormL1_Cuda<<<num_blocks, qlm::block_size, 0, stream>>>(src.Data(), length, dst.Data());
        }
        else if (norm == Norm_t::L2_NORM)
        {
            Dot(src, src, dst, stream);
            VectorNormSqrt_Cuda<<<1, 1, 0, stream>>>(dst.Data());
        }
        else if (norm == Norm_t::INF_NORM)
        {
            // INF_NORM should be computed with Max, but Max is not implemented yet.
            // Max(src, dst, stream);
        }
    }

    template void Norm<MemType::GPU>(const Vector<MemType::GPU>&, Array<1, MemType::GPU>&, const Norm_t, cudaStream_t);
    template void Norm<MemType::UM>(const Vector<MemType::UM>&, Array<1, MemType::UM>&, const Norm_t, cudaStream_t);
}
