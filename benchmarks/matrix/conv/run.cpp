#include "call.hpp"

#include "bench_common.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;

    qlm::Timer<qlm::usec> reference_timer{};
    qlm::Timer<qlm::usec> timer{};

    const auto output_shape = [](int rows, int cols, int kernel_rows,
                                 int kernel_cols, qlm::ConvMode mode)
    {
        switch (mode)
        {
        case qlm::ConvMode::FULL:
            return std::pair<int, int>{rows + kernel_rows - 1,
                                       cols + kernel_cols - 1};
        case qlm::ConvMode::SAME:
            return std::pair<int, int>{rows, cols};
        case qlm::ConvMode::VALID:
            return std::pair<int, int>{
                std::max(0, rows - kernel_rows + 1),
                std::max(0, cols - kernel_cols + 1)};
        }
        return std::pair<int, int>{0, 0};
    };

    // case Parameters
    const auto& [variant, param, rows, cols, kernel_rows, kernel_cols, mode] = bench::BENCH_CASE;
    const auto [dst_rows, dst_cols] = output_shape(rows, cols, kernel_rows, kernel_cols, mode);

    // prepare input Data
    const std::size_t src_count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t kernel_count = static_cast<std::size_t>(kernel_rows) * static_cast<std::size_t>(kernel_cols);
    const std::vector<float> src = bench::MakeRandom(src_count, 0.0f, 1.0f);
    const std::vector<float> kernel = bench::MakeRandom(kernel_count, 0.0f, 1.0f);

    qlm::Matrix<qlm::MemType::CPU> src_cpu(rows, cols);
    qlm::Matrix<qlm::MemType::CPU> kernel_cpu(kernel_rows, kernel_cols);
    qlm::Matrix<qlm::MemType::CPU> output_cpu(dst_rows, dst_cols);
    std::copy(src.begin(), src.end(), src_cpu.Data());
    std::copy(kernel.begin(), kernel.end(), kernel_cpu.Data());

    qlm::Matrix<qlm::MemType::GPU> src_gpu(rows, cols);
    qlm::Matrix<qlm::MemType::GPU> kernel_gpu(kernel_rows, kernel_cols);
    qlm::Matrix<qlm::MemType::GPU> output_gpu(dst_rows, dst_cols);
    src_gpu.FromCPU(src.data(), rows, cols);
    kernel_gpu.FromCPU(kernel.data(), kernel_rows, kernel_cols);

    // Reference call
    reference_timer.Start();
    test::Conv(src_cpu, kernel_cpu, output_cpu, mode);
    reference_timer.End();

    // GPU calls
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // warm-up
    qlm::Conv(src_gpu, kernel_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);

    timer.Start();
    qlm::Conv(src_gpu, kernel_gpu, output_gpu, mode, stream);
    cudaStreamSynchronize(stream);
    timer.End();

    // verify the result
    const bench::CheckResult check = bench::VerifySNR(output_cpu, output_gpu, 100.0);

    // print the results
    bench::PrintMatrixResult("Conv", variant,
                             std::to_string(rows) + "x" + std::to_string(cols),
                             param, check, reference_timer, timer);

    cudaStreamDestroy(stream);
    return check.pass ? 0 : 1;
}
