#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"
#include "print_types.hpp"

struct MatrixConv : ::testing::TestWithParam<std::tuple<
    int, // src rows
    int, // src cols
    int, // ker rows
    int, // ker cols
    float, // min val
    float, // max val
    qlm::ConvMode,
    int, // src stride increment
    int, // ker stride increment
    int  // dst stride increment
    >>
{};

TEST_P(MatrixConv, Test_MatrixConv)
{
    constexpr float snr_threshold_db = 100.0f;
    auto& [src_rows, src_cols, ker_rows, ker_cols, min_val, max_val, mode, src_stride_inc, ker_stride_inc, dst_stride_inc] = GetParam();

    test::PrintParameter(src_rows, "src_rows");
    test::PrintParameter(src_cols, "src_cols");
    test::PrintParameter(ker_rows, "ker_rows");
    test::PrintParameter(ker_cols, "ker_cols");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(mode, "conv_mode");
    test::PrintParameter(src_stride_inc, "src_stride_inc");
    test::PrintParameter(ker_stride_inc, "ker_stride_inc");
    test::PrintParameter(dst_stride_inc, "dst_stride_inc");

    int dst_rows = 0;
    int dst_cols = 0;
    if (mode == qlm::ConvMode::FULL) {
        dst_rows = src_rows + ker_rows - 1;
        dst_cols = src_cols + ker_cols - 1;
    } else if (mode == qlm::ConvMode::SAME) {
        dst_rows = src_rows;
        dst_cols = src_cols;
    } else { // VALID
        dst_rows = std::max(0, src_rows - ker_rows + 1);
        dst_cols = std::max(0, src_cols - ker_cols + 1);
    }

    const int src_stride = src_cols + src_stride_inc;
    const int ker_stride = ker_cols + ker_stride_inc;
    const int dst_stride = dst_cols + dst_stride_inc;

    // input matrices
    qlm::Matrix<qlm::MemType::UM> src{ src_rows, src_cols, src_stride };
    qlm::Matrix<qlm::MemType::UM> kernel{ ker_rows, ker_cols, ker_stride };

    // output matrices
    qlm::Matrix<qlm::MemType::UM> dst_cpu{ dst_rows, dst_cols, dst_stride };
    qlm::Matrix<qlm::MemType::UM> dst_gpu{ dst_rows, dst_cols, dst_stride };

    // initialize
    src.RandomInit(min_val, max_val);
    kernel.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // run cpu reference
    timer_cpu.Start();
    test::Conv(src, kernel, dst_cpu, mode);
    timer_cpu.End();

    // run gpu
    timer_gpu.Start();
    qlm::Conv(src, kernel, dst_gpu, mode, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    test::PrintTime(timer_cpu, timer_gpu);

    bool res = test::TestCompare_SNR(dst_cpu, dst_gpu, snr_threshold_db);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

INSTANTIATE_TEST_CASE_P(
    Test_MatrixConv, MatrixConv,
    ::testing::Combine(
        ::testing::Values(16, 33, 1080),
        ::testing::Values(16, 45, 480),
        ::testing::Values(3, 7),
        ::testing::Values(3, 7),
        ::testing::Values(-1.0f),
        ::testing::Values(1.0f),
        ::testing::Values(
            qlm::ConvMode::FULL,
            qlm::ConvMode::SAME,
            qlm::ConvMode::VALID
        ),
        // Non-trivial strides are covered by Test_MatrixConvStride.
        ::testing::Values(0),
        ::testing::Values(0),
        ::testing::Values(0)
    )
);

TEST(MatrixConvStride, Test_MatrixConvStride)
{
    constexpr float snr_threshold_db = 100.0f;
    constexpr int src_rows = 9;
    constexpr int src_cols = 11;
    constexpr int ker_rows = 3;
    constexpr int ker_cols = 4;
    constexpr int src_stride = src_cols + 2;
    constexpr int ker_stride = ker_cols + 3;

    const qlm::ConvMode modes[] = { qlm::ConvMode::FULL, qlm::ConvMode::SAME, qlm::ConvMode::VALID };
    for (const qlm::ConvMode mode : modes)
    {
        int dst_rows = 0;
        int dst_cols = 0;
        if (mode == qlm::ConvMode::FULL)
        {
            dst_rows = src_rows + ker_rows - 1;
            dst_cols = src_cols + ker_cols - 1;
        }
        else if (mode == qlm::ConvMode::SAME)
        {
            dst_rows = src_rows;
            dst_cols = src_cols;
        }
        else
        {
            dst_rows = std::max(0, src_rows - ker_rows + 1);
            dst_cols = std::max(0, src_cols - ker_cols + 1);
        }

        const int dst_stride = dst_cols + 5;
        qlm::Matrix<qlm::MemType::UM> src{ src_rows, src_cols, src_stride };
        qlm::Matrix<qlm::MemType::UM> kernel{ ker_rows, ker_cols, ker_stride };
        qlm::Matrix<qlm::MemType::UM> dst_cpu{ dst_rows, dst_cols, dst_stride };
        qlm::Matrix<qlm::MemType::UM> dst_gpu{ dst_rows, dst_cols, dst_stride };
        src.RandomInit(-1.0f, 1.0f);
        kernel.RandomInit(-1.0f, 1.0f);

        cudaStream_t stream;
        cudaStreamCreate(&stream);

        test::Conv(src, kernel, dst_cpu, mode);
        qlm::Conv(src, kernel, dst_gpu, mode, stream);
        cudaStreamSynchronize(stream);

        EXPECT_TRUE(test::TestCompare_SNR(dst_cpu, dst_gpu, snr_threshold_db));

        cudaStreamDestroy(stream);
    }
}
