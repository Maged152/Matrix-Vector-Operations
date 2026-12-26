#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct VectorSum : ::testing::TestWithParam<std::tuple<
    int,   // length
    float, // min value
    float  // max value
    >>
{};


// Define a parameterized test case
TEST_P(VectorSum, Test_VectorSum)
{
    constexpr float threshold = 40.0f;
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
    test::Sum(src, dst_cpu);
    timer_cpu.End();

    // Sum accumulates into the existing result value; initialize it first.
    qlm::SetMemory(dst_gpu.Data(), 1, 0.0f, qlm::MemType::UM);

    // run gpu code
    timer_gpu.Start();
    qlm::Sum(src, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    // print time
    test::PrintTime(timer_cpu, timer_gpu);

    // compare the results
    bool res = test::TestCompare_SNR(dst_cpu, dst_gpu, threshold);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_VectorSum, VectorSum,
    ::testing::Combine(
        ::testing::Values(7, 256, 5000, 20000, 200000, 2000000),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f)
    ));