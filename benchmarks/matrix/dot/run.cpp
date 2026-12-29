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
    const auto& [variant, param, size] = bench::BENCH_CASE;
    const std::size_t count = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);

    // prepare input Data
    const std::vector<float> a = bench::MakeRandom(count, 0.0f, 1.0f);
    const std::vector<float> b = bench::MakeRandom(count, 0.0f, 1.0f);

    qlm::Matrix<qlm::MemType::CPU> a_cpu(size, size);
    qlm::Matrix<qlm::MemType::CPU> b_cpu(size, size);
    qlm::Matrix<qlm::MemType::CPU> output_cpu(size, size);
    std::copy(a.begin(), a.end(), a_cpu.Data());
    std::copy(b.begin(), b.end(), b_cpu.Data());

    qlm::Matrix<qlm::MemType::GPU> a_gpu(size, size);
    qlm::Matrix<qlm::MemType::GPU> b_gpu(size, size);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(size, size);
    a_gpu.FromCPU(a.data(), size, size);
    b_gpu.FromCPU(b.data(), size, size);

    // Reference call
    reference_timer.Start();
    test::Dot(a_cpu, b_cpu, output_cpu);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Dot(a_gpu, b_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Dot(a_gpu, b_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintMatrixResult("Dot", variant,
                             std::to_string(size) + "x" + std::to_string(size),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
