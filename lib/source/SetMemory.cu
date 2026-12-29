#include "memory.hpp"
#include "device_utils.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>

namespace qlm
{
    namespace
    {
        __global__ void SetMemory_Cuda(float* ptr, const std::size_t length, const float value)
        {
            const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < length)
            {
                ptr[idx] = value;
            }
        }
    }

    void SetMemory(float* const ptr, const std::size_t length, const float value,
                   const MemType mem_type, cudaStream_t stream)
    {
        if (ptr == nullptr || length == 0)
        {
            return;
        }

        switch (mem_type)
        {
            case MemType::CPU:
            case MemType::PINNED:
                std::fill(ptr, ptr + length, value);
                return;

            case MemType::GPU:
            case MemType::UM:
                break;

            default:
                throw std::invalid_argument("Unknown memory type");
        }

        // Ignore any pre-existing sticky CUDA error so it is not attributed to this call.
        (void)cudaGetLastError();

        const std::size_t num_blocks = (length + qlm::block_size - 1) / qlm::block_size;
        SetMemory_Cuda<<<static_cast<unsigned int>(num_blocks), qlm::block_size, 0, stream>>>(ptr, length, value);

        const cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(launch_err));
        }
    }
}
