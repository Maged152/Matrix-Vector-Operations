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
    class Matrix
    {
        private:
            float* data = nullptr;
            int columns = 0;
            int rows = 0;
            int stride = 0;

        public:
            Matrix() = default;
            Matrix(const int rows, const int columns, const int stride = -1)
            {
                Alloc(rows, columns, stride);
            }
            Matrix(const Matrix& other)
            {
                if (other.data != nullptr && other.rows > 0 && other.columns > 0)
                {
                    Alloc(other.rows, other.columns, other.stride);
                    try
                    {
                        CopyMemory(data, other.data, static_cast<std::size_t>(stride) * rows, mem_type, mem_type);
                    }
                    catch (...)
                    {
                        FreeMemory(data, mem_type);
                        rows = columns = stride = 0;
                        throw;
                    }
                }
            }
            Matrix(Matrix&& other) noexcept
                : data(other.data), columns(other.columns), rows(other.rows), stride(other.stride)
            {
                other.data = nullptr;
                other.columns = 0;
                other.rows = 0;
                other.stride = 0;
            }
            ~Matrix()
            {
                FreeMemory(data, mem_type);
            }

            Matrix& operator=(const Matrix& other)
            {
                if (this != &other)
                {
                    Matrix copy(other);
                    *this = std::move(copy);
                }
                return *this;
            }

            Matrix& operator=(Matrix&& other) noexcept
            {
                if (this != &other)
                {
                    FreeMemory(data, mem_type);
                    data = other.data;
                    columns = other.columns;
                    rows = other.rows;
                    stride = other.stride;
                    other.data = nullptr;
                    other.columns = 0;
                    other.rows = 0;
                    other.stride = 0;
                }
                return *this;
            }

        public:
            float* Data() { return data; }
            const float* Data() const { return data; }

            void Set(const int r, const int c, const float value)
            {
                if (r >= 0 && r < rows && c >= 0 && c < columns)
                {
                    CopyMemory(&data[r * stride + c], &value, 1, mem_type, MemType::CPU);
                }
            }

            float Get(const int r, const int c) const
            {
                float value = std::numeric_limits<float>::signaling_NaN();
                if (r >= 0 && r < rows && c >= 0 && c < columns)
                {
                    CopyMemory(&value, &data[r * stride + c], 1, MemType::CPU, mem_type);
                }
                return value;
            }

            int Columns() const
            {
                return columns;
            }

            int Rows() const
            {
                return rows;
            }

            int Stride() const
            {
                return stride;
            }

            void Alloc(const int rows, const int columns, const int stride = -1)
            {
                FreeMemory(data, mem_type);
                this->rows = 0;
                this->columns = 0;
                this->stride = 0;

                if (rows > 0 && columns > 0)
                {
                    const int effective_stride = (stride > 0 && stride >= columns) ? stride : columns;
                    data = AllocMemory(static_cast<std::size_t>(rows) * effective_stride, mem_type);
                    this->stride = effective_stride;
                    this->rows = rows;
                    this->columns = columns;
                }
            }

            void FromCPU(const float* src, const int rows, const int columns, const int stride = -1)
            {
                Alloc(rows, columns, stride);
                if (data != nullptr && src != nullptr)
                {
                    for (int r = 0; r < this->rows; r++)
                    {
                        CopyMemory(&data[r * this->stride], &src[r * columns], static_cast<std::size_t>(columns), mem_type, MemType::CPU);
                    }
                }
            }

            void ToCPU(float* dst, const int rows, const int columns) const
            {
                if (data != nullptr && dst != nullptr && rows == this->rows && columns == this->columns)
                {
                    for (int r = 0; r < this->rows; r++)
                    {
                        CopyMemory(&dst[r * columns], &data[r * stride], static_cast<std::size_t>(columns), MemType::CPU, mem_type);
                    }
                }
            }

            void Zeros(cudaStream_t stream = 0)
            {
                SetMemory(data, static_cast<std::size_t>(rows) * static_cast<std::size_t>(stride), 0.0f, mem_type, stream);
            }

            void SetValues(const float value, cudaStream_t stream = 0)
            {
                SetMemory(data, static_cast<std::size_t>(rows) * static_cast<std::size_t>(stride), value, mem_type, stream);
            }

            void PrefetchToGPU() const
            {
                if constexpr (mem_type == MemType::UM)
                {
                    if (data != nullptr && rows > 0 && columns > 0)
                    {
                        int device_id = 0;
                        if (cudaGetDevice(&device_id) == cudaSuccess)
                        {
                            if (cudaMemPrefetchAsync(data, static_cast<std::size_t>(rows) * stride * sizeof(float), device_id) != cudaSuccess)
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
                    if (data != nullptr && rows > 0 && columns > 0)
                    {
                        cudaMemPrefetchAsync(data, static_cast<std::size_t>(rows) * stride * sizeof(float), cudaCpuDeviceId);
                    }
                }
            }

            // print matrix
            void Print() const
            {
                for (int r = 0; r < rows; r++)
                {
                    int number_digits = 5;

                    for (int c = 0; c < columns; c++)
                    {
                        float element = this->Get(r, c);

                        if (element != 0)
                        {
                            int digits = static_cast<int>(std::log10(std::abs(element))) + 1;
                            number_digits = digits >= 5 ? 0 : 5 - digits;
                        }

                        std::cout << std::fixed << std::setprecision(number_digits) << element << " ";
                    }
                    std::cout << std::endl;
                }
            }

            // random initialization
            void RandomInit(const float min_value, const float max_value)
            {
                std::random_device rd;
                std::mt19937 gen(rd());
                std::uniform_real_distribution<float> dis(min_value, max_value);

                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < columns; c++)
                    {
                        this->Set(r, c, dis(gen));
                    }
                }
            }

            void LinearInit()
            {
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < columns; c++)
                    {
                        const int i = r * columns + c;
                        this->Set(r, c, static_cast<float>(i));
                    }
                }
            }
    };
}
