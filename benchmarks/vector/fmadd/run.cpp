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
    const std::size_t count = static_cast<std::size_t>(length);

    // prepare input Data
    const std::vector<float> a = bench::MakeRandom(count, -10.0f, 10.0f);
    const std::vector<float> b = bench::MakeRandom(count, -10.0f, 10.0f);
    const std::vector<float> c = bench::MakeRandom(count, -10.0f, 10.0f);

    CpuVector a_cpu;
    a_cpu.FromCPU(a.data(), length);
    CpuVector b_cpu;
    b_cpu.FromCPU(b.data(), length);
    CpuVector c_cpu;
    c_cpu.FromCPU(c.data(), length);
    CpuVector output_cpu(length);

    GpuVector a_gpu;
    a_gpu.FromCPU(a.data(), length);
    GpuVector b_gpu;
    b_gpu.FromCPU(b.data(), length);
    GpuVector c_gpu;
    c_gpu.FromCPU(c.data(), length);
    GpuVector output_gpu(length);

    // Reference call
    reference_timer.Start();
    test::FMAdd<qlm::MemType::CPU>(a_cpu, b_cpu, c_cpu, output_cpu);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::FMAdd<qlm::MemType::GPU>(a_gpu, b_gpu, c_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::FMAdd<qlm::MemType::GPU>(a_gpu, b_gpu, c_gpu, output_gpu, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintVectorResult("FMAdd", variant, length, param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
