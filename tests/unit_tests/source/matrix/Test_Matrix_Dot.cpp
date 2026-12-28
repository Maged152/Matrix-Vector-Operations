#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct MatrixDot : ::testing::TestWithParam<std::tuple<
    int,   // d0
    int,   // d1
    int,   // d2
    float, // min value
    float  // max value
    >>
{};


// Define a parameterized test case
TEST_P(MatrixDot, Test_MatrixDot)
{
    constexpr float snr_threshold_db = 100.0f;
    // extract the parameters
    auto& [d0, d1, d2, min_val, max_val] = GetParam();

    // print the parameters
    test::PrintParameter(d0, "d0");
    test::PrintParameter(d1, "d1");
    test::PrintParameter(d2, "d2");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // cpu Matrices
    test::Matrix src1_cpu{ d0, d1 };
    test::Matrix src2_cpu{ d1, d2 };
    test::Matrix dst_cpu{ d0, d2 };

    // gpu Matrices
    qlm::Matrix<qlm::MemType::UM> src1_gpu{ d0, d1 };
    qlm::Matrix<qlm::MemType::UM> src2_gpu{ d1, d2 };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ d0, d2 };

    // random initialization
    src1_cpu.LinearInit();
    src2_cpu.LinearInit();

    // copy to gpu
    src1_gpu.FromCPU(src1_cpu.data, src1_cpu.rows, src1_cpu.columns);
    src2_gpu.FromCPU(src2_cpu.data, src2_cpu.rows, src2_cpu.columns);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // run cpu code
    timer_cpu.Start();
    test::Dot(src1_cpu, src2_cpu, dst_cpu);
    timer_cpu.End();

    // run gpu code
    timer_gpu.Start();
    qlm::Dot(src1_gpu, src2_gpu, dst_gpu, stream);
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

    test::Matrix src0_cpu{ d0, d1 };
    test::Matrix src1_cpu{ d1, d2 };
    test::Matrix dst_cpu{ d0, d2 };
    src0_cpu.LinearInit();
    src1_cpu.LinearInit();

    qlm::Matrix<qlm::MemType::UM> src0_gpu{ d0, d1, src0_stride };
    qlm::Matrix<qlm::MemType::UM> src1_gpu{ d1, d2, src1_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ d0, d2, dst_stride };
    src0_gpu.FromCPU(src0_cpu.data, d0, d1);
    src1_gpu.FromCPU(src1_cpu.data, d1, d2);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Dot(src0_gpu, src1_gpu, dst_gpu, stream);
    cudaStreamSynchronize(stream);

    test::Dot(src0_cpu, src1_cpu, dst_cpu);
    bool res = test::TestCompare(dst_cpu, dst_gpu, 0.01f);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_MatrixDot, MatrixDot,
    ::testing::Combine(
        ::testing::Values(7, 100, 512, 2000),
        ::testing::Values(7, 100, 512, 2000),
        ::testing::Values(7, 100, 512, 2000),
        ::testing::Values(0.0f),
        ::testing::Values(100.0f)
    ));