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

    // case Parameters
    const auto& [variant, param, rows, cols, mode] = bench::BENCH_CASE;
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    // prepare input Data
    const std::vector<float> input = bench::MakeRandom(count, -10.0f, 10.0f);

    qlm::Matrix<qlm::MemType::CPU> input_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::CPU> output_cpu(rows, cols);
    std::copy(input.begin(), input.end(), input_cpu.Data());

    qlm::Matrix<qlm::MemType::GPU> input_gpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(rows, cols);
    input_gpu.FromCPU(input.data(), rows, cols);

    // Reference call
    reference_timer.Start();
    test::Activation(input_cpu, output_cpu, mode);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Activation(input_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Activation(input_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintMatrixResult("Activation", variant,
                             std::to_string(rows) + "x" + std::to_string(cols),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
