#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <stdexcept>

struct MatrixScalarMul : ::testing::TestWithParam<std::tuple<
    int,   // rows
    int,   // cols
    float, // min value
    float, // max value
    int,   // src stride increment
    int    // dst stride increment
    >>
{};

TEST_P(MatrixScalarMul, Test_MatrixScalarMul)
{
    constexpr float threshold = 0.0f;
    constexpr float scalar_value = 5.0f;
    auto& [rows, cols, min_val, max_val, src_stride_inc, dst_stride_inc] = GetParam();
    const int src_stride = cols + src_stride_inc;
    const int dst_stride = cols + dst_stride_inc;

    test::PrintParameter(rows, "rows");
    test::PrintParameter(cols, "cols");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(src_stride_inc, "src_stride_inc");
    test::PrintParameter(dst_stride_inc, "dst_stride_inc");
    test::PrintParameter(scalar_value, "scalar_value");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // input matrix
    qlm::Matrix<qlm::MemType::UM> src{ rows, cols, src_stride };
    src.RandomInit(min_val, max_val);

    // scalar value
    qlm::Array<1, qlm::MemType::UM> val;
    val.Set(0, scalar_value);

    // output matrices
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, dst_stride };

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    timer_cpu.Start();
    test::Mul(src, scalar_value, dst_cpu);
    timer_cpu.End();

    timer_gpu.Start();
    qlm::Mul(src, val, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    test::PrintTime(timer_cpu, timer_gpu);

    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

TEST(MatrixScalarMulStride, Test_MatrixScalarMulStride)
{
    constexpr int rows = 5;
    constexpr int cols = 7;
    constexpr int stride_inc = 2;
    constexpr int stride = cols + stride_inc;
    constexpr float scalar_value = -2.5f;

    qlm::Matrix<qlm::MemType::UM> src{ rows, cols, stride };
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, stride + 2 };
    src.RandomInit(-10.0f, 10.0f);

    qlm::Array<1, qlm::MemType::UM> val;
    val.Set(0, scalar_value);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    test::Mul(src, scalar_value, dst_cpu);
    qlm::Mul(src, val, dst_gpu, stream);
    cudaStreamSynchronize(stream);

    bool res = test::TestCompare(dst_cpu, dst_gpu, 0.0f);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

TEST(MatrixScalarMulMismatch, Test_MatrixScalarMulMismatch)
{
    qlm::Matrix<qlm::MemType::UM> src{ 4, 5 };
    qlm::Matrix<qlm::MemType::UM> dst{ 5, 4 };
    qlm::Array<1, qlm::MemType::UM> val;
    val.Set(0, 2.0f);

    EXPECT_THROW(qlm::Mul(src, val, dst), std::invalid_argument);
}

INSTANTIATE_TEST_CASE_P(
    Test_MatrixScalarMul, MatrixScalarMul,
    ::testing::Combine(
        ::testing::Values(7, 100, 512),
        ::testing::Values(5, 64, 256),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f),
        // Non-trivial strides are covered by Test_MatrixScalarMulStride.
        ::testing::Values(0),
        ::testing::Values(0)
    ));
