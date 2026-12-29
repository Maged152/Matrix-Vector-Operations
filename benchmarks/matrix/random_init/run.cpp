#include "call.hpp"

#include "bench_common.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <cstddef>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;

    qlm::Timer<qlm::usec> reference_timer{};
    qlm::Timer<qlm::usec> timer{};

    // case Parameters
    const auto& [variant, param, rows, cols, min_value, max_value, seed] = bench::BENCH_CASE;

    qlm::Matrix<qlm::MemType::CPU> output_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(rows, cols);

    // Reference call
    reference_timer.Start();
    output_cpu.RandomInit(min_value, max_value, seed);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    output_gpu.RandomInit(min_value, max_value, seed, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    output_gpu.RandomInit(min_value, max_value, seed, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify that both CPU and GPU values stay within the requested range
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(output_gpu.Stride());
    std::vector<float> host_values(count, 0.0f);
    bench::CopyD2H(host_values.data(), output_gpu.Data(), count);
    const std::size_t out_of_range =
        bench::CountOutOfRange(output_cpu.Data(), count, min_value, max_value) +
        bench::CountOutOfRange(host_values.data(), count, min_value, max_value);
    const bench::CheckResult check{out_of_range == 0, std::to_string(out_of_range), 0.0f};

    // print the results
    bench::PrintRandomResult("RandomInit", variant,
                             std::to_string(rows) + "x" + std::to_string(cols),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
