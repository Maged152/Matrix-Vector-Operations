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
    const auto& [variant, param, length] = bench::BENCH_CASE;

    // prepare input Data
    const std::vector<float> input = bench::MakeRandom(static_cast<std::size_t>(length), 0.0f, 1.0f);

    CpuVector input_cpu;
    input_cpu.FromCPU(input.data(), length);

    GpuVector input_gpu;
    input_gpu.FromCPU(input.data(), length);

    float result_cpu = 0.0f;
    GpuElement result_gpu;

    // Reference call
    reference_timer.Start();
    test::Sum<qlm::MemType::CPU>(input_cpu, result_cpu);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Sum<qlm::MemType::GPU>(input_gpu, result_gpu, stream);
    cudaStreamSynchronize(stream);

    qlm::SetMemory(result_gpu.Data(), 1, 0.0f, qlm::MemType::GPU, 0);

    timer.Start();
    qlm::Sum<qlm::MemType::GPU>(input_gpu, result_gpu, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifyScalarReduction(static_cast<double>(result_cpu), result_gpu);

    // print the results
    bench::PrintScalarResult("Sum", variant, length, param, result_cpu, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
