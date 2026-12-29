#pragma once

#include <cuda_runtime.h>

#include "matrix_vector_op.hpp"
#include "timer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

inline constexpr qlm::MemType CpuMem = qlm::MemType::CPU;
inline constexpr qlm::MemType GpuMem = qlm::MemType::GPU;

using CpuVector = qlm::Vector<CpuMem>;
using GpuVector = qlm::Vector<GpuMem>;
using GpuElement = qlm::Array<1, GpuMem>;

namespace bench
{
    struct CheckResult
    {
        bool pass = false;
        std::string metric;
        float actual = 0.0f;
    };

    inline std::string FormatGeneral(double value, int precision = 6)
    {
        if (!std::isfinite(value))
        {
            return "N/A";
        }
        std::ostringstream out;
        out << std::setprecision(precision) << value;
        return out.str();
    }

    inline std::string FormatFixed(double value, int precision = 3)
    {
        if (!std::isfinite(value))
        {
            return "N/A";
        }
        std::ostringstream out;
        out << std::fixed << std::setprecision(precision) << value;
        return out.str();
    }

    inline CheckResult CheckSNR(double signal_energy, double noise_energy,
                                double threshold_db)
    {
        if (!std::isfinite(signal_energy) || !std::isfinite(noise_energy))
        {
            return {false, "N/A"};
        }
        if (noise_energy == 0.0)
        {
            return {true, "inf", 0.0f};
        }
        if (signal_energy <= 0.0)
        {
            return {false, "-inf"};
        }
        const double snr_db = 10.0 * std::log10(signal_energy / noise_energy);
        return {snr_db >= threshold_db, FormatGeneral(snr_db),
                static_cast<float>(snr_db)};
    }

    inline CheckResult CheckScalarReduction(double ref, float actual)
    {
        if (!std::isfinite(ref) || !std::isfinite(static_cast<double>(actual)))
        {
            return {false, "non-finite"};
        }
        const double error = std::fabs(static_cast<double>(actual) - ref);
        const double tolerance = 1e-4 * std::max(1.0, std::fabs(ref));
        return {error <= tolerance, FormatGeneral(error), actual};
    }

    inline std::vector<float> MakeRandom(std::size_t count, float min_value, float max_value,
                                         std::uint32_t seed = 0x5EED1234u)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(min_value, max_value);
        std::vector<float> values(count);
        for (float& value : values)
        {
            value = dist(rng);
        }
        return values;
    }

    inline void CheckCuda(cudaError_t err, const char* context)
    {
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
        }
    }

    inline void CopyD2H(float* dst, const float* src, std::size_t count)
    {
        if (count == 0)
        {
            return;
        }
        CheckCuda(cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToHost),
                  "synchronous device-to-host copy");
    }

    inline CheckResult VerifyScalarReduction(double reference, const GpuElement& gpu_result)
    {
        float actual = 0.0f;
        CopyD2H(&actual, gpu_result.Data(), 1);
        return CheckScalarReduction(reference, actual);
    }

    inline CheckResult ComputeSNR(const float* reference, const float* actual,
                                  std::size_t count, double threshold_db)
    {
        double signal_energy = 0.0;
        double noise_energy = 0.0;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double ref_value = static_cast<double>(reference[i]);
            const double actual_value = static_cast<double>(actual[i]);
            signal_energy += ref_value * ref_value;
            const double noise = ref_value - actual_value;
            noise_energy += noise * noise;
        }
        return CheckSNR(signal_energy, noise_energy, threshold_db);
    }

    inline CheckResult VerifySNR(const CpuVector& reference, const GpuVector& gpu_actual,
                                 double threshold_db = 100.0)
    {
        const std::size_t count = static_cast<std::size_t>(reference.Length());
        std::vector<float> downloaded(count, 0.0f);
        CopyD2H(downloaded.data(), gpu_actual.Data(), count);
        return ComputeSNR(reference.Data(), downloaded.data(), count, threshold_db);
    }

    inline std::size_t CountOutOfRange(const float* values, const std::size_t count,
                                       const float min_value, const float max_value)
    {
        std::size_t invalid_count = 0;
        for (std::size_t i = 0; i < count; ++i)
        {
            const float value = values[i];
            if (!(value >= min_value && value <= max_value))
            {
                ++invalid_count;
            }
        }
        return invalid_count;
    }

    template <qlm::MemType ref_mem_type, qlm::MemType mem_type>
    inline CheckResult VerifySNR(const qlm::Matrix<ref_mem_type>& reference, const qlm::Matrix<mem_type>& gpu_actual,
                                 double threshold_db = 100.0)
    {
        const std::size_t rows = static_cast<std::size_t>(gpu_actual.Rows());
        const std::size_t cols = static_cast<std::size_t>(gpu_actual.Columns());
        const std::size_t count = rows * cols;
        std::vector<float> reference_values(count, 0.0f);
        std::vector<float> downloaded(count, 0.0f);
        for (std::size_t r = 0; r < rows; ++r)
        {
            for (std::size_t c = 0; c < cols; ++c)
            {
                reference_values[r * cols + c] = reference.Get(static_cast<int>(r), static_cast<int>(c));
            }
            CopyD2H(downloaded.data() + r * cols,
                    gpu_actual.Data() + r * static_cast<std::size_t>(gpu_actual.Stride()), cols);
        }
        return ComputeSNR(reference_values.data(), downloaded.data(), count, threshold_db);
    }

    inline void PrintField(const char* label, const std::string& value)
    {
        std::cout << std::left << std::setw(11) << label << ": " << value << '\n';
    }

    inline void PrintResultHeader(const char* operation, const char* variant)
    {
        std::cout << "=== " << operation << " [" << variant << "] ===\n";
    }

    inline void PrintCaseFields(const std::string& size, const char* param)
    {
        PrintField("Size", size);
        PrintField("Param", param[0] == '\0' ? "-" : param);
    }

    inline std::string FormatSpeedup(double cpu_time, double gpu_time)
    {
        if (!std::isfinite(cpu_time) || !std::isfinite(gpu_time) || gpu_time <= 0.0)
        {
            return "N/A";
        }
        return FormatGeneral(cpu_time / gpu_time, 3) + "x";
    }

    inline void PrintTimingFields(const qlm::Timer<qlm::usec>& reference_timer,
                                  const qlm::Timer<qlm::usec>& gpu_timer)
    {
        const double cpu_us = static_cast<double>(reference_timer.Elapsed());
        const double gpu_us = static_cast<double>(gpu_timer.Elapsed());
        PrintField("CPU time", FormatFixed(cpu_us / 1000.0, 3) + " ms");
        PrintField("GPU time", FormatFixed(gpu_us / 1000.0, 3) + " ms");
        PrintField("Speedup", FormatSpeedup(cpu_us, gpu_us));
    }

    inline void PrintScalarResult(const char* operation, const char* variant, int size,
                                  const char* param, double cpu_result,
                                  const CheckResult& check,
                                  const qlm::Timer<qlm::usec>& reference_timer,
                                  const qlm::Timer<qlm::usec>& gpu_timer)
    {
        PrintResultHeader(operation, variant);
        PrintField("Status", check.pass ? "PASS" : "FAIL");
        PrintCaseFields(std::to_string(size), param);
        PrintTimingFields(reference_timer, gpu_timer);
        PrintField("CPU result", FormatGeneral(cpu_result, 9));
        PrintField("GPU result", FormatGeneral(static_cast<double>(check.actual), 9));
        PrintField("Max error", check.metric);
        std::cout << '\n';
    }

    inline void PrintVectorResult(const char* operation, const char* variant, int size,
                                  const char* param, const CheckResult& check,
                                  const qlm::Timer<qlm::usec>& reference_timer,
                                  const qlm::Timer<qlm::usec>& gpu_timer)
    {
        PrintResultHeader(operation, variant);
        PrintField("Status", check.pass ? "PASS" : "FAIL");
        PrintCaseFields(std::to_string(size), param);
        PrintTimingFields(reference_timer, gpu_timer);
        PrintField("SNR", check.metric + " dB");
        std::cout << '\n';
    }

    inline void PrintMatrixResult(const char* operation, const char* variant,
                                  const std::string& size, const char* param,
                                  const CheckResult& check,
                                  const qlm::Timer<qlm::usec>& reference_timer,
                                  const qlm::Timer<qlm::usec>& gpu_timer)
    {
        PrintResultHeader(operation, variant);
        PrintField("Status", check.pass ? "PASS" : "FAIL");
        PrintCaseFields(size, param);
        PrintTimingFields(reference_timer, gpu_timer);
        PrintField("SNR", check.metric + " dB");
        std::cout << '\n';
    }

    inline void PrintRandomResult(const char* operation, const char* variant,
                                  const std::string& size, const char* param,
                                  const CheckResult& check,
                                  const qlm::Timer<qlm::usec>& reference_timer,
                                  const qlm::Timer<qlm::usec>& gpu_timer)
    {
        PrintResultHeader(operation, variant);
        PrintField("Status", check.pass ? "PASS" : "FAIL");
        PrintCaseFields(size, param);
        PrintTimingFields(reference_timer, gpu_timer);
        PrintField("Out of range", check.metric);
        std::cout << '\n';
    }
}
