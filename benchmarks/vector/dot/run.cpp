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
    const std::vector<float> a = bench::MakeRandom(static_cast<std::size_t>(length), 0.0f, 1.0f);
    const std::vector<float> b = bench::MakeRandom(static_cast<std::size_t>(length), 0.0f, 1.0f);

    CpuVector a_cpu;
    a_cpu.FromCPU(a.data(), length);
    CpuVector b_cpu;
    b_cpu.FromCPU(b.data(), length);

    GpuVector a_gpu;
    a_gpu.FromCPU(a.data(), length);
    GpuVector b_gpu;
    b_gpu.FromCPU(b.data(), length);

    float result_cpu = 0.0f;
    GpuElement result_gpu;

    // Reference call
    reference_timer.Start();
    test::Dot<qlm::MemType::CPU>(a_cpu, b_cpu, result_cpu);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Dot<qlm::MemType::GPU>(a_gpu, b_gpu, result_gpu, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Dot<qlm::MemType::GPU>(a_gpu, b_gpu, result_gpu, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifyScalarReduction(static_cast<double>(result_cpu), result_gpu);

    // print the results
    bench::PrintScalarResult("Dot", variant, length, param, result_cpu, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
