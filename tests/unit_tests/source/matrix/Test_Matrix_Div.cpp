#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


struct MatrixDiv : ::testing::TestWithParam<std::tuple<
    int,   // rows
    int,   // cols
    float, // min value
    float, // max value
    int,   // src1 stride increment
    int,   // src2 stride increment
    int    // dst stride increment
    >>
{};

TEST_P(MatrixDiv, Test_MatrixDiv)
{
    constexpr float threshold = 0.0f;
    auto& [rows, cols, min_val, max_val, src1_stride_inc, src2_stride_inc, dst_stride_inc] = GetParam();
    const int src1_stride = cols + src1_stride_inc;
    const int src2_stride = cols + src2_stride_inc;
    const int dst_stride = cols + dst_stride_inc;

    test::PrintParameter(rows, "rows");
    test::PrintParameter(cols, "cols");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(src1_stride_inc, "src1_stride_inc");
    test::PrintParameter(src2_stride_inc, "src2_stride_inc");
    test::PrintParameter(dst_stride_inc, "dst_stride_inc");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // input matrices
    qlm::Matrix<qlm::MemType::UM> src1{ rows, cols, src1_stride };
    qlm::Matrix<qlm::MemType::UM> src2{ rows, cols, src2_stride };

    // output matrices
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, dst_stride };

    // random initialization
    src1.RandomInit(min_val, max_val);
    src2.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    timer_cpu.Start();
    test::Div(src1, src2, dst_cpu);
    timer_cpu.End();

    timer_gpu.Start();
    qlm::Div(src1, src2, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    test::PrintTime(timer_cpu, timer_gpu);

    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

// Note: min values are > 0 to avoid division by zero,
// and every min value must be less than every max value
INSTANTIATE_TEST_CASE_P(
    Test_MatrixDiv, MatrixDiv,
    ::testing::Combine(
        ::testing::Values(7, 100, 512),
        ::testing::Values(5, 64, 256),
        ::testing::Values(1.0f, 10.0f),
        ::testing::Values(11.0f, 100.0f),
        // Non-trivial strides are covered by Test_MatrixDivStride.
        ::testing::Values(0),
        ::testing::Values(0),
        ::testing::Values(0)
    ));

TEST(MatrixDivStride, Test_MatrixDivStride)
{
    constexpr float threshold = 0.0f;
    constexpr int rows = 9;
    constexpr int cols = 11;
    constexpr int src1_stride = cols + 2;
    constexpr int src2_stride = cols + 3;
    constexpr int dst_stride = cols + 5;

    qlm::Matrix<qlm::MemType::UM> src1{ rows, cols, src1_stride };
    qlm::Matrix<qlm::MemType::UM> src2{ rows, cols, src2_stride };
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, dst_stride };
    src1.RandomInit(1.0f, 10.0f);
    src2.RandomInit(1.0f, 10.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    test::Div(src1, src2, dst_cpu);
    qlm::Div(src1, src2, dst_gpu, stream);
    cudaStreamSynchronize(stream);

    EXPECT_TRUE(test::TestCompare(dst_cpu, dst_gpu, threshold));

    cudaStreamDestroy(stream);
}
