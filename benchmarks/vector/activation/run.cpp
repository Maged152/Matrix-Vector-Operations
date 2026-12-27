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
    const auto& [variant, param, length, mode] = bench::BENCH_CASE;

    // prepare input Data
    const std::vector<float> input = bench::MakeRandom(static_cast<std::size_t>(length), -10.0f, 10.0f);

    CpuVector input_cpu;
    input_cpu.FromCPU(input.data(), length);
    CpuVector output_cpu(length);

    GpuVector input_gpu;
    input_gpu.FromCPU(input.data(), length);
    GpuVector output_gpu(length);

    // Reference call
    reference_timer.Start();
    test::Activation<qlm::MemType::CPU>(input_cpu, output_cpu, mode);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Activation<qlm::MemType::GPU>(input_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Activation<qlm::MemType::GPU>(input_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintVectorResult("Activation", variant, length, param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
