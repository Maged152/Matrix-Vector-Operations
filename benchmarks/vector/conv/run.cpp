#include "call.hpp"

#include "bench_common.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <algorithm>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;

    qlm::Timer<qlm::usec> reference_timer{};
    qlm::Timer<qlm::usec> timer{};

    const auto output_length = [](int input_length, int kernel_length,
                                  qlm::ConvMode mode)
    {
        switch (mode)
        {
        case qlm::ConvMode::FULL:
            return input_length + kernel_length - 1;
        case qlm::ConvMode::SAME:
            return input_length;
        case qlm::ConvMode::VALID:
            return std::max(0, input_length - kernel_length + 1);
        }
        return 0;
    };

    // case Parameters
    const auto& [variant, param, input_length, kernel_length, mode] = bench::BENCH_CASE;
    const int result_length = output_length(input_length, kernel_length, mode);

    // prepare input Data
    const std::vector<float> input = bench::MakeRandom(static_cast<std::size_t>(input_length), 0.0f, 1.0f);
    const std::vector<float> kernel = bench::MakeRandom(static_cast<std::size_t>(kernel_length), 0.0f, 1.0f);

    CpuVector input_cpu;
    input_cpu.FromCPU(input.data(), input_length);
    CpuVector kernel_cpu;
    kernel_cpu.FromCPU(kernel.data(), kernel_length);
    CpuVector output_cpu(result_length);

    GpuVector input_gpu;
    input_gpu.FromCPU(input.data(), input_length);
    GpuVector kernel_gpu;
    kernel_gpu.FromCPU(kernel.data(), kernel_length);
    GpuVector output_gpu(result_length);

    // Reference call
    reference_timer.Start();
    test::Conv<qlm::MemType::CPU>(input_cpu, kernel_cpu, output_cpu, mode);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Conv<qlm::MemType::GPU>(input_gpu, kernel_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Conv<qlm::MemType::GPU>(input_gpu, kernel_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintVectorResult("Conv", variant, input_length, param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
