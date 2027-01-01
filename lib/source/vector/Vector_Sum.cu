#include "vector_processor/VectorProcessor_Reduction.hpp"

namespace qlm
{
    /*
     warp shuffle
      __global__ void VectorSum_Cuda(const float* in, const int length, float* result)
    {
        const int tid = threadIdx.x;
        const int gid = blockIdx.x * blockDim.x * 2 + tid;

        const int warp_id = tid / WARP_SIZE;
        const int lane = tid % WARP_SIZE;

        __shared__ float partial_sum[WARP_SIZE];

        // Load elements & do first add of reduction
        const float second_element = (gid + blockDim.x < length) ? in[gid + blockDim.x] : 0.0f;
        float val = in[gid] + second_element;

        for (int s = WARP_SIZE / 2; s > 0; s >>= 1) 
        { 
            val += __shfl_down_sync(0xFFFFFFFF, val, s);
        }

        if (lane == 0) partial_sum[warp_id] = val;

        __syncthreads();

        if (warp_id == 0) 
        {
            // reload val from shared memory
           val = (tid < (blockDim.x / WARP_SIZE)) ? partial_sum[tid] : 0.0f;

            for (int s = WARP_SIZE / 2; s > 0; s >>= 1) 
            { 
                val += __shfl_down_sync(0xFFFFFFFF, val, s);
            }

            if (tid == 0) 
            {
                atomicAdd(result, val);
            }
        }
    }
    */

    template<MemType mem_type>
    void Sum(const Vector<mem_type>& src, Array<1, mem_type>& result, cudaStream_t stream)
	{
        VectorProcessor_Reduction<mem_type, qlm::ReductionAdd>(src, result, 0.0f, stream);
	}

    template void Sum<MemType::GPU>(const Vector<MemType::GPU>&, Array<1, MemType::GPU>&, cudaStream_t);
    template void Sum<MemType::UM>(const Vector<MemType::UM>&, Array<1, MemType::UM>&, cudaStream_t);
}