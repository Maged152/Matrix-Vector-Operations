#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <cstddef>
#include <vector>

TEST(MatrixRandomInit, Test_MatrixRandomInit)
{
    constexpr int rows = 1000;
    constexpr int cols = 1000;
    constexpr float min_value = -1.0f;
    constexpr float max_value = 1.0f;
    constexpr unsigned long long seed = 42;
    constexpr double threshold = 0.02;

    test::PrintParameter(rows, "rows");
    test::PrintParameter(cols, "cols");
    test::PrintParameter(min_value, "min_value");
    test::PrintParameter(max_value, "max_value");
    test::PrintParameter(seed, "seed");
    test::PrintParameter(threshold, "threshold");

    qlm::Matrix<qlm::MemType::CPU> cpu_matrix{ rows, cols };
    qlm::Matrix<qlm::MemType::GPU> gpu_matrix{ rows, cols };

    cpu_matrix.RandomInit(min_value, max_value, seed);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    gpu_matrix.RandomInit(min_value, max_value, seed, stream);
    cudaStreamSynchronize(stream);

    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(gpu_matrix.Stride());
    std::vector<float> gpu_host(count, 0.0f);
    qlm::CopyMemory(gpu_host.data(), gpu_matrix.Data(), count, qlm::MemType::CPU, qlm::MemType::GPU);

    EXPECT_TRUE(test::CheckRandom(cpu_matrix.Data(), count, min_value, max_value, threshold));
    EXPECT_TRUE(test::CheckRandom(gpu_host, min_value, max_value, threshold));

    cudaStreamDestroy(stream);
}
