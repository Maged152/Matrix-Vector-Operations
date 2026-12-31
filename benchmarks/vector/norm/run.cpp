#include "call.hpp"
#include "bench_common.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;

    qlm::Timer<qlm::usec> reference_timer{};
    qlm::Timer<qlm::usec> timer{};

    // case Parameters
    const auto& [variant, param, length, norm] = bench::BENCH_CASE;

    // prepare input Data
    const std::vector<float> input = bench::MakeRandom(static_cast<std::size_t>(length), -10.0f, 10.0f);

    CpuVector input_cpu;
    input_cpu.FromCPU(input.data(), length);

    GpuVector input_gpu;
    input_gpu.FromCPU(input.data(), length);

    float result_cpu = 0.0f;
    GpuElement result_gpu;

    // Reference call
    reference_timer.Start();
    test::Norm<qlm::MemType::CPU>(input_cpu, result_cpu, norm);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Norm<qlm::MemType::GPU>(input_gpu, result_gpu, norm, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Norm<qlm::MemType::GPU>(input_gpu, result_gpu, norm, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifyScalarReduction(static_cast<double>(result_cpu), result_gpu);

    // print the results
    bench::PrintScalarResult("Norm", variant, length, param, result_cpu, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
