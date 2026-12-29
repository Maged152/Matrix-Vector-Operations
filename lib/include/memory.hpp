#pragma once
#include "types.hpp"
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>

namespace qlm
{
    [[nodiscard]] inline float* AllocMemory(const std::size_t length, const MemType mem_type)
    {
        if (length == 0)
        {
            return nullptr;
        }

        const std::size_t bytes = length * sizeof(float);
        float* ptr = nullptr;
        cudaError_t err = cudaSuccess;

        switch (mem_type)
        {
            case MemType::CPU:
                return new float[length];

            case MemType::GPU:
                err = cudaMalloc(&ptr, bytes);
                break;

            case MemType::PINNED:
                err = cudaMallocHost(&ptr, bytes);
                break;

            case MemType::UM:
                err = cudaMallocManaged(&ptr, bytes);
                break;

            default:
                throw std::invalid_argument("Unknown memory type");
        }

        if (err != cudaSuccess)
        {
            throw std::bad_alloc();
        }

        return ptr;
    }

    inline void CopyMemory(float* const dst, const float* const src, const std::size_t length,
                           const MemType dst_mem_type, const MemType src_mem_type)
    {
        if (dst == nullptr || src == nullptr || length == 0)
        {
            return;
        }

        const auto is_host_accessible = [](const MemType mem_type)
        {
            switch (mem_type)
            {
                case MemType::CPU:
                case MemType::PINNED:
                case MemType::UM:
                    // These memory types are host-accessible.
                    return true;

                case MemType::GPU:
                    return false;

                default:
                    throw std::invalid_argument("Unknown memory type");
            }
        };

        const bool dst_host_accessible = is_host_accessible(dst_mem_type);
        const bool src_host_accessible = is_host_accessible(src_mem_type);
        const std::size_t bytes = length * sizeof(float);

        if (dst_host_accessible && src_host_accessible)
        {
            std::memcpy(dst, src, bytes);
            return;
        }

        cudaMemcpyKind kind = cudaMemcpyDefault;

        if (dst_host_accessible)
        {
            // Source is GPU memory.
            kind = cudaMemcpyDeviceToHost;
        }
        else if (src_host_accessible)
        {
            // Destination is GPU memory.
            kind = cudaMemcpyHostToDevice;
        }
        else
        {
            // Both are GPU memory.
            kind = cudaMemcpyDeviceToDevice;
        }

        const cudaError_t err = cudaMemcpy(dst, src, bytes, kind);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(err));
        }
    }

    // Fill a contiguous buffer with a single value.
    void SetMemory(float* ptr, std::size_t length, const float value, const MemType mem_type, cudaStream_t stream = 0);

    inline void FreeMemory(float*& ptr, const MemType mem_type) noexcept
    {
        if (ptr == nullptr)
        {
            return;
        }

        switch (mem_type)
        {
            case MemType::CPU:
                delete[] ptr;
                ptr = nullptr;
                break;

            case MemType::GPU:
            case MemType::UM:
                (void)cudaFree(ptr);
                ptr = nullptr;
                break;

            case MemType::PINNED:
                (void)cudaFreeHost(ptr);
                ptr = nullptr;
                break;
        }
    }

    // Fill contiguous storage with uniform pseudo-random values in [min_value, max_value].
    // GPU/UM: data must be 16-byte aligned (container allocations satisfy this).
    // Seed reproducibility is per backend, length, memory type, launch configuration
    // (block size / grid cap), and CUDA implementation; it is not index-stable.
    void FillUniform(float* data, const std::size_t length,
                     const float min_value, const float max_value,
                     const unsigned long long seed, const MemType mem_type,
                     cudaStream_t stream = 0);
}
