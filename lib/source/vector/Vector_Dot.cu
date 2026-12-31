#include "matrix_vector_op.hpp"

namespace qlm
{
    __global__ void VectorDot_Cuda(const float* in0, const float* in1, const int length, float* result)
    {
        const int tid = threadIdx.x;
        const int gid = blockIdx.x * blockDim.x * 2 + tid;

        __shared__ float partial_sum[qlm::block_size];

        // Load elements & do first add of reduction
        const float first_element = (gid < length) ? in0[gid] * in1[gid] : 0.0f;
        const float second_element = (gid + blockDim.x < length) ? in0[gid + blockDim.x] * in1[gid + blockDim.x] : 0.0f;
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


    template<MemType mem_type>
    void Dot(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Array<1, mem_type>& result, cudaStream_t stream)
	{
        qlm::SetMemory(result.Data(), 1, 0.0f, mem_type, stream);
        const int length = std::min(src0.Length(), src1.Length());
        const int num_blocks = (length + (qlm::block_size * 2) - 1) / (qlm::block_size * 2);
        
        VectorDot_Cuda<<<num_blocks, qlm::block_size, 0, stream>>>(src0.Data(), src1.Data(), length, result.Data());
	}

    template void Dot<MemType::GPU>(const Vector<MemType::GPU>&, const Vector<MemType::GPU>&, Array<1, MemType::GPU>&, cudaStream_t);
    template void Dot<MemType::UM>(const Vector<MemType::UM>&, const Vector<MemType::UM>&, Array<1, MemType::UM>&, cudaStream_t);
}