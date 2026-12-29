#include "call.hpp"

#include "bench_common.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <string>

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;

    qlm::Timer<qlm::usec> reference_timer{};
    qlm::Timer<qlm::usec> timer{};

    // case Parameters
    const auto& [variant, param, rows, cols, value] = bench::BENCH_CASE;

    qlm::Matrix<qlm::MemType::CPU> output_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(rows, cols);

    // Reference call
    reference_timer.Start();
    test::SetValues(output_cpu, value);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    output_gpu.SetValues(value, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    output_gpu.SetValues(value, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintMatrixResult("SetValues", variant,
                             std::to_string(rows) + "x" + std::to_string(cols),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
