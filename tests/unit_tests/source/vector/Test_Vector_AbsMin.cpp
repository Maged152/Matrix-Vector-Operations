#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"
#include <limits>


// Define the test parameters types
struct VectorAbsMin : ::testing::TestWithParam<std::tuple<
    int,   // length
    float, // min value
    float  // max value
    >>
{};


// Define a parameterized test case
TEST_P(VectorAbsMin, Test_VectorAbsMin)
{
    constexpr float threshold = 0.0f;
    // extract the parameters
    auto& [length, min_val, max_val] = GetParam();

    // print the parameters
    test::PrintParameter(length, "length");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    float dst_cpu = 0.0f;
    qlm::Array<1, qlm::MemType::UM> dst_gpu;

    // input vector
    qlm::Vector<qlm::MemType::UM> src{ length };

    // random initialization
    src.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // run cpu code
    timer_cpu.Start();
    test::AbsMin(src, dst_cpu);
    timer_cpu.End();

    // AbsMin overwrites the destination; prefill with a low sentinel to verify.
    qlm::SetMemory(dst_gpu.Data(), 1, std::numeric_limits<float>::lowest(), qlm::MemType::UM, stream);
    cudaStreamSynchronize(stream);

    // run gpu code
    timer_gpu.Start();
    qlm::AbsMin(src, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    // print time
    test::PrintTime(timer_cpu, timer_gpu);

    // compare the results
    bool res = test::TestCompare_SNR(dst_cpu, dst_gpu, threshold);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


TEST(VectorAbsMin, AllNegative)
{
    constexpr int length = 1024;

    float dst_cpu = 0.0f;
    qlm::Array<1, qlm::MemType::UM> dst_gpu;

    qlm::Vector<qlm::MemType::UM> src{ length };
    src.RandomInit(-100.0f, -1.0f);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    test::AbsMin(src, dst_cpu);
    qlm::AbsMin(src, dst_gpu, stream);
    cudaStreamSynchronize(stream);

    bool res = test::TestCompare_SNR(dst_cpu, dst_gpu, 0.0f);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_VectorAbsMin, VectorAbsMin,
    ::testing::Combine(
        ::testing::Values(7, 256, 5000, 20000, 200000, 2000000),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f)
    ));
