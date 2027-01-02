#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <stdexcept>

struct MatrixActivation : ::testing::TestWithParam<std::tuple<
    int,                 // rows
    int,                 // cols
    float,               // min value
    float,               // max value
    qlm::ActivationMode, // activation mode
    int,                 // src stride increment
    int                  // dst stride increment
    >>
{};

TEST_P(MatrixActivation, Test_MatrixActivation)
{
    constexpr float snr_threshold_db = 100.0f;
    auto& [rows, cols, min_val, max_val, mode, src_stride_inc, dst_stride_inc] = GetParam();
    const int src_stride = cols + src_stride_inc;
    const int dst_stride = cols + dst_stride_inc;

    test::PrintParameter(rows, "rows");
    test::PrintParameter(cols, "cols");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(mode, "mode");
    test::PrintParameter(src_stride_inc, "src_stride_inc");
    test::PrintParameter(dst_stride_inc, "dst_stride_inc");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // input matrix
    qlm::Matrix<qlm::MemType::UM> src{ rows, cols, src_stride };
    src.RandomInit(min_val, max_val);

    // output matrices
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, dst_stride };

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // run cpu code
    timer_cpu.Start();
    test::Activation(src, dst_cpu, mode);
    timer_cpu.End();

    // run gpu code
    timer_gpu.Start();
    qlm::Activation(src, dst_gpu, mode, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    // print time
    test::PrintTime(timer_cpu, timer_gpu);

    // compare the results
    bool res = test::TestCompare_SNR(dst_cpu, dst_gpu, snr_threshold_db);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

TEST(MatrixActivationMismatch, Test_MatrixActivationMismatch)
{
    qlm::Matrix<qlm::MemType::UM> src{ 4, 5 };
    qlm::Matrix<qlm::MemType::UM> dst{ 5, 4 };

    EXPECT_THROW(qlm::Activation(src, dst, qlm::ActivationMode::RELU), std::invalid_argument);
}

// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_MatrixActivation, MatrixActivation,
    ::testing::Combine(
        ::testing::Values(7, 512),
        ::testing::Values(5, 64),
        ::testing::Values(-10.0f, 0.0f),
        ::testing::Values(1.0f, 10.0f),
        ::testing::Values(
            qlm::ActivationMode::STEP,
            qlm::ActivationMode::LINEAR,
            qlm::ActivationMode::SIGMOID,
            qlm::ActivationMode::RELU,
            qlm::ActivationMode::TANH,
            qlm::ActivationMode::LEAKY_RELU,
            qlm::ActivationMode::SWISH,
            qlm::ActivationMode::ELU,
            qlm::ActivationMode::GELU
        ),
        // Non-trivial strides are covered by Test_MatrixActivationStride.
        ::testing::Values(0),
        ::testing::Values(0)
    ));

TEST(MatrixActivationStride, Test_MatrixActivationStride)
{
    constexpr float snr_threshold_db = 100.0f;
    constexpr int rows = 9;
    constexpr int cols = 11;
    constexpr int src_stride = cols + 2;
    constexpr int dst_stride = cols + 4;

    const qlm::ActivationMode modes[] = {
        qlm::ActivationMode::STEP,
        qlm::ActivationMode::LINEAR,
        qlm::ActivationMode::SIGMOID,
        qlm::ActivationMode::RELU,
        qlm::ActivationMode::TANH,
        qlm::ActivationMode::LEAKY_RELU,
        qlm::ActivationMode::SWISH,
        qlm::ActivationMode::ELU,
        qlm::ActivationMode::GELU
    };
    qlm::Matrix<qlm::MemType::UM> src{ rows, cols, src_stride };
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ rows, cols, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ rows, cols, dst_stride };
    src.RandomInit(-10.0f, 10.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    for (const qlm::ActivationMode mode : modes)
    {
        test::Activation(src, dst_cpu, mode);
        qlm::Activation(src, dst_gpu, mode, stream);
        cudaStreamSynchronize(stream);

        EXPECT_TRUE(test::TestCompare_SNR(dst_cpu, dst_gpu, snr_threshold_db));
    }

    cudaStreamDestroy(stream);
}
