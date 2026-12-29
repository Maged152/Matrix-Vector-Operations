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

    const auto& [variant, param, rows, cols, scalar_value] = bench::BENCH_CASE;
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    const std::vector<float> input = bench::MakeRandom(count, -10.0f, 10.0f);

    qlm::Matrix<qlm::MemType::CPU> input_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::CPU> output_cpu(rows, cols);
    std::copy(input.begin(), input.end(), input_cpu.Data());

    qlm::Matrix<qlm::MemType::GPU> input_gpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(rows, cols);
    GpuElement scalar_gpu;
    input_gpu.FromCPU(input.data(), rows, cols);
    scalar_gpu.Set(0, scalar_value);

    reference_timer.Start();
    test::Div(input_cpu, scalar_value, output_cpu);
    reference_timer.End();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Div(input_gpu, scalar_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Div(input_gpu, scalar_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    bench::PrintMatrixResult("Div", variant,
                             std::to_string(rows) + "x" + std::to_string(cols),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
