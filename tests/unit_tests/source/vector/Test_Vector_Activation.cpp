#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct VectorActivation : ::testing::TestWithParam<std::tuple<
    int,                 // length
    float,               // min value
    float,               // max value
    qlm::ActivationMode  // activation mode
    >>
{};


// Define a parameterized test case
TEST_P(VectorActivation, Test_VectorActivation)
{
    constexpr float snr_threshold_db = 100.0f;
    // extract the parameters
    auto& [length, min_val, max_val, mode] = GetParam();

    // print the parameters
    test::PrintParameter(length, "length");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(mode, "mode");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    // input vector
    qlm::Vector<qlm::MemType::UM> src{ length };

    // output vectors
    qlm::Vector<qlm::MemType::UM> dst_cpu{ length };
    qlm::Vector<qlm::MemType::UM> dst_gpu{ length };

    // random initialization
    src.RandomInit(min_val, max_val);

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


// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_VectorActivation, VectorActivation,
    ::testing::Combine(
        ::testing::Values(7, 100, 5000, 20000, 200000, 2000000),
        ::testing::Values(-10.0f, -1.0f, 0.0f),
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
        )
    ));