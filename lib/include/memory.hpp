#pragma once
#include "types.hpp"
#include <cstddef>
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
}
