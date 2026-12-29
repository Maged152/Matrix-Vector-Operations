#pragma once

#include <limits>
#include <cstring>
#include <random>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <utility>
#include "types.hpp"
#include "memory.hpp"

namespace qlm
{
    template<MemType mem_type>
    class Vector 
    {
        private:
            float* data = nullptr;
            int length = 0;

        public:
            Vector() = default;
            Vector(int length) : length(length)
            {
                Alloc(length);
            }
            Vector(const Vector& other)
            {
                if (other.data != nullptr && other.length > 0)
                {
                    data = AllocMemory(static_cast<std::size_t>(other.length), mem_type);
                    try
                    {
                        CopyMemory(data, other.data, static_cast<std::size_t>(other.length), mem_type, mem_type);
                        length = other.length;
                    }
                    catch (...)
                    {
                        FreeMemory(data, mem_type);
                        throw;
                    }
                }
            }
            Vector(Vector&& other) noexcept : data(other.data), length(other.length)
            {
                other.data = nullptr;
                other.length = 0;
            }
            ~Vector()
            {
                FreeMemory(data, mem_type);
            }

            Vector& operator=(const Vector& other)
            {
                if (this != &other)
                {
                    Vector copy(other);
                    *this = std::move(copy);
                }
                return *this;
            }

            Vector& operator=(Vector&& other) noexcept
            {
                if (this != &other)
                {
                    FreeMemory(data, mem_type);
                    data = other.data;
                    length = other.length;
                    other.data = nullptr;
                    other.length = 0;
                }
                return *this;
            }

        public:
            float* Data() { return data; }
            const float* Data() const { return data; }

            void Set(const int i, const float value)
            {
                if (i >= 0 && i < length)
                {
                    CopyMemory(&data[i], &value, 1, mem_type, MemType::CPU);
                }
            }

            float Get(const int i) const
            {
                float value = std::numeric_limits<float>::signaling_NaN();
                if (i >= 0 && i < length)
                {
                    CopyMemory(&value, &data[i], 1, MemType::CPU, mem_type);
                }
                return value;
            }

            int Length() const
            {
                return length;
            }

            void Alloc(const int len)
            {
                FreeMemory(data, mem_type);
                length = 0;

                if (len > 0)
                {
                    data = AllocMemory(static_cast<std::size_t>(len), mem_type);
                    length = len;
                }
            }

            void FromCPU(const float* src, const int len)
            {
                Alloc(len);
                if (data != nullptr && src != nullptr)
                {
                    CopyMemory(data, src, static_cast<std::size_t>(length), mem_type, MemType::CPU);
                }
            }

            void ToCPU(float* dst, const int len) const
            {
                if (data != nullptr && dst != nullptr && len == length)
                {
                    CopyMemory(dst, data, static_cast<std::size_t>(length), MemType::CPU, mem_type);
                }
            }

            void Zeros(cudaStream_t stream = 0)
            {
                SetMemory(data, static_cast<std::size_t>(length), 0.0f, mem_type, stream);
            }

            void SetValues(const float value, cudaStream_t stream = 0)
            {
                SetMemory(data, static_cast<std::size_t>(length), value, mem_type, stream);
            }

            void PrefetchToGPU() const
            {
                if constexpr (mem_type == MemType::UM)
                {
                    if (data != nullptr && length > 0)
                    {
                        int device_id = 0;
                        if (cudaGetDevice(&device_id) == cudaSuccess)
                        {
                            if (cudaMemPrefetchAsync(data, length * sizeof(float), device_id) != cudaSuccess)
                            {
                                // Prefetch is only a hint; clear the sticky error if it is unsupported.
                                (void)cudaGetLastError();
                            }
                        }
                        else
                        {
                            (void)cudaGetLastError();
                        }
                    }
                }
            }

            void PrefetchToCPU() const
            {
                if constexpr (mem_type == MemType::UM)
                {
                    if (data != nullptr && length > 0)
                    {
                        cudaMemPrefetchAsync(data, length * sizeof(float), cudaCpuDeviceId);
                    }
                }
            }

            // print vector
            void Print() const
            {
                int number_digits = 5;

                for (int l = 0; l < length; l++)
                {
                    float element = this->Get(l);

                    if (element != 0)
                    {
                        int digits = static_cast<int>(std::log10(std::abs(element))) + 1;
                        number_digits = digits >= 5 ? 0 : 5 - digits;
                    }

                    std::cout << std::fixed << std::setprecision(number_digits) << element << " ";
                }
            }

            // random initialization
            void RandomInit(const float min_value, const float max_value)
            {
                std::random_device rd;
                std::mt19937 gen(rd());
                std::uniform_real_distribution<float> dis(min_value, max_value);

                for (int i = 0; i < length; i++)
                {
                    this->Set(i, dis(gen));
                }
            }
    };
}