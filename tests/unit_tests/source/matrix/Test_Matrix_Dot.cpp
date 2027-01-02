#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct MatrixDot : ::testing::TestWithParam<std::tuple<
    int,   // d0
    int,   // d1
    int,   // d2
    float, // min value
    float, // max value
    int,   // src1 stride increment
    int,   // src2 stride increment
    int    // dst stride increment
    >>
{};


// Define a parameterized test case
TEST_P(MatrixDot, Test_MatrixDot)
{
    constexpr float snr_threshold_db = 100.0f;
    // extract the parameters
    auto& [d0, d1, d2, min_val, max_val, src1_stride_inc, src2_stride_inc, dst_stride_inc] = GetParam();
    const int src1_stride = d1 + src1_stride_inc;
    const int src2_stride = d2 + src2_stride_inc;
    const int dst_stride = d2 + dst_stride_inc;

    // print the parameters
    test::PrintParameter(d0, "d0");
    test::PrintParameter(d1, "d1");
    test::PrintParameter(d2, "d2");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(src1_stride_inc, "src1_stride_inc");
    test::PrintParameter(src2_stride_inc, "src2_stride_inc");
    test::PrintParameter(dst_stride_inc, "dst_stride_inc");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // input matrices
    qlm::Matrix<qlm::MemType::UM> src1{ d0, d1, src1_stride };
    qlm::Matrix<qlm::MemType::UM> src2{ d1, d2, src2_stride };

    // output matrices
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ d0, d2, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ d0, d2, dst_stride };

    // initialization
    src1.LinearInit();
    src2.LinearInit();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // run cpu code
    timer_cpu.Start();
    test::Dot(src1, src2, dst_cpu);
    timer_cpu.End();

    // run gpu code
    timer_gpu.Start();
    qlm::Dot(src1, src2, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    // print time
    test::PrintTime(timer_cpu, timer_gpu);

    // compare the results
    bool res = test::TestCompare_SNR(dst_cpu, dst_gpu, snr_threshold_db);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

TEST(MatrixDotStride, Test_MatrixDotStride)
{
    constexpr int d0 = 5;
    constexpr int d1 = 7;
    constexpr int d2 = 6;
    constexpr int src0_stride = 9;
    constexpr int src1_stride = 10;
    constexpr int dst_stride = 8;

    qlm::Matrix<qlm::MemType::UM> src0{ d0, d1, src0_stride };
    qlm::Matrix<qlm::MemType::UM> src1{ d1, d2, src1_stride };
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ d0, d2, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ d0, d2, dst_stride };
    src0.LinearInit();
    src1.LinearInit();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Dot(src0, src1, dst_gpu, stream);
    cudaStreamSynchronize(stream);

    test::Dot(src0, src1, dst_cpu);
    bool res = test::TestCompare(dst_cpu, dst_gpu, 0.01f);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_MatrixDot, MatrixDot,
    ::testing::Combine(
        ::testing::Values(7, 100, 512),
        ::testing::Values(7, 100, 512),
        ::testing::Values(7, 100, 512),
        ::testing::Values(0.0f),
        ::testing::Values(100.0f),
        // Non-trivial strides are covered by Test_MatrixDotStride.
        ::testing::Values(0),
        ::testing::Values(0),
        ::testing::Values(0)
    ));
