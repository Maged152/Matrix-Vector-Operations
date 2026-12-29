#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

struct MatrixZeros : ::testing::TestWithParam<std::tuple<
    int,   // rows
    int,   // cols
    int    // stride increment
    >>
{};

TEST_P(MatrixZeros, Test_MatrixZeros)
{
    constexpr float threshold = 0.0f;
    auto& [rows, cols, stride_inc] = GetParam();
    const int stride = cols + stride_inc;

    test::PrintParameter(rows, "rows");
    test::PrintParameter(cols, "cols");
    test::PrintParameter(stride_inc, "stride_inc");

    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, stride };

    test::SetValues(dst_cpu, 1.0f);
    test::Zeros(dst_cpu);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::SetMemory(dst_gpu.Data(), static_cast<std::size_t>(rows) * static_cast<std::size_t>(stride),
                   1.0f, qlm::MemType::UM, stream);
    dst_gpu.Zeros(stream);
    cudaStreamSynchronize(stream);

    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

INSTANTIATE_TEST_CASE_P(
    Test_MatrixZeros, MatrixZeros,
    ::testing::Combine(
        ::testing::Values(7, 100, 512),
        ::testing::Values(5, 64, 256),
        ::testing::Values(0, 3)));
