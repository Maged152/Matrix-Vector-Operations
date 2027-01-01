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

    const auto& [variant, param, rows, cols] = bench::BENCH_CASE;
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    const std::vector<float> input1 = bench::MakeRandom(count, -10.0f, 10.0f);
    const std::vector<float> input2 = bench::MakeRandom(count, -10.0f, 10.0f);

    qlm::Matrix<qlm::MemType::CPU> input1_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::CPU> input2_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::CPU> output_cpu(rows, cols);
    std::copy(input1.begin(), input1.end(), input1_cpu.Data());
    std::copy(input2.begin(), input2.end(), input2_cpu.Data());

    qlm::Matrix<qlm::MemType::GPU> input1_gpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> input2_gpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(rows, cols);
    input1_gpu.FromCPU(input1.data(), rows, cols);
    input2_gpu.FromCPU(input2.data(), rows, cols);

    reference_timer.Start();
    test::AbsMax(input1_cpu, input2_cpu, output_cpu);
    reference_timer.End();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::AbsMax(input1_gpu, input2_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::AbsMax(input1_gpu, input2_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    bench::PrintMatrixResult("AbsMax", variant,
                             std::to_string(rows) + "x" + std::to_string(cols),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
