#include "memory.hpp"

#include "device_utils.hpp"

#include <curand_kernel.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace qlm
{
    namespace
    {
        constexpr std::size_t max_blocks = 1024;

        __global__ void FillUniformKernel(float* data, const std::size_t length,
                                          const float min_value, const float range,
                                          const unsigned long long seed)
        {
            const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
            const std::size_t vector_count = (length + 3) / 4;
            // Vector and Matrix storage comes from cudaMalloc/cudaMallocManaged and is
            // 16-byte aligned, as required by these float4 stores.
            float4* data_vec = reinterpret_cast<float4*>(data);

            curandStatePhilox4_32_10_t state;
            curand_init(seed, tid, 0, &state);

            for (std::size_t i = tid; i < vector_count; i += grid_stride)
            {
                // curand_uniform4 returns values in (0, 1]. Mathematically 1 - r is in [0, 1),
                // but float rounding can produce exactly 1.0f, so max_value is possible.
                const float4 random = curand_uniform4(&state);
                float4 values;
                values.x = fmaf(range, 1.0f - random.x, min_value);
                values.y = fmaf(range, 1.0f - random.y, min_value);
                values.z = fmaf(range, 1.0f - random.z, min_value);
                values.w = fmaf(range, 1.0f - random.w, min_value);

                const std::size_t base = i * 4;
                if (base + 4 <= length)
                {
                    data_vec[i] = values;
                }
                else
                {
                    data[base] = values.x;
                    if (base + 1 < length)
                    {
                        data[base + 1] = values.y;
                    }
                    if (base + 2 < length)
                    {
                        data[base + 2] = values.z;
                    }
                    if (base + 3 < length)
                    {
                        data[base + 3] = values.w;
                    }
                }
            }
        }
    }

    void FillUniform(float* data, const std::size_t length,
                     const float min_value, const float max_value,
                     const unsigned long long seed, const MemType mem_type,
                     cudaStream_t stream)
    {
        if (data == nullptr || length == 0)
        {
            return;
        }

        switch (mem_type)
        {
            case MemType::CPU:
            case MemType::PINNED:
            {
                std::mt19937_64 gen(seed);
                std::uniform_real_distribution<float> distribution(min_value, max_value);
                for (std::size_t i = 0; i < length; i++)
                {
                    data[i] = distribution(gen);
                }
                return;
            }

            case MemType::GPU:
            case MemType::UM:
                break;

            default:
                throw std::invalid_argument("Unknown memory type");
        }

        // Ignore any pre-existing sticky CUDA error so it is not attributed to this call.
        (void)cudaGetLastError();

        const float range = max_value - min_value;
        const std::size_t vector_count = (length + 3) / 4;
        const std::size_t needed_blocks = (vector_count + qlm::block_size - 1) / qlm::block_size;
        const unsigned int num_blocks = static_cast<unsigned int>(std::min(needed_blocks, max_blocks));

        FillUniformKernel<<<num_blocks, qlm::block_size, 0, stream>>>(data, length, min_value, range, seed);

        const cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(launch_err));
        }

        // UM can be read by the CPU right away, so wait for the kernel.
        if (mem_type == MemType::UM)
        {
            const cudaError_t sync_err = cudaStreamSynchronize(stream);
            if (sync_err != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(sync_err));
            }
        }
    }
}
