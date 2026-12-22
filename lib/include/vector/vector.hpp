#pragma once

#include <limits>
#include <cstring>
#include <random>
#include <iostream>
#include <iomanip>
#include <cmath>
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
            Vector(const Vector& other) : length(other.length)
            {
                Alloc(length);
                if (data != nullptr && other.data != nullptr)
                {
                    CopyMemory(data, other.data, static_cast<std::size_t>(length), mem_type, mem_type);
                }
            }
            ~Vector()
            {
                FreeMemory(data, mem_type);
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

            void PrefetchToGPU() const
            {
                if constexpr (mem_type == MemType::UM)
                {
                    if (data != nullptr && length > 0)
                    {
                        int device_id = 0;
                        cudaGetDevice(&device_id);
                        cudaMemPrefetchAsync(data, length * sizeof(float), device_id);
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