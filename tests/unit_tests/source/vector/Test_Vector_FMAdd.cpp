#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct VectorFMAdd : ::testing::TestWithParam<std::tuple<
    int,   // length
    float, // min value
    float  // max value
    >>
{};


// Define a parameterized test case
TEST_P(VectorFMAdd, Test_VectorFMAdd)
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

    // input vectors
    qlm::Vector<qlm::MemType::UM> src1{ length };
    qlm::Vector<qlm::MemType::UM> src2{ length };
    qlm::Vector<qlm::MemType::UM> src3{ length };

    // output vectors
    qlm::Vector<qlm::MemType::UM> dst_cpu{ length };
    qlm::Vector<qlm::MemType::UM> dst_gpu{ length };

    // random initialization
    src1.RandomInit(min_val, max_val);
    src2.RandomInit(min_val, max_val);
    src3.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // run cpu code
    timer_cpu.Start();
    test::FMAdd(src1, src2, src3, dst_cpu);
    timer_cpu.End();

    // run gpu code
    timer_gpu.Start();
    qlm::FMAdd(src1, src2, src3, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    // print time
    test::PrintTime(timer_cpu, timer_gpu);

    // compare the results
    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);

    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


// Instantiate the test case with combinations of values
INSTANTIATE_TEST_CASE_P(
    Test_VectorFMAdd, VectorFMAdd,
    ::testing::Combine(
        ::testing::Values(7, 100, 5000, 20000, 200000, 2000000),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f)
    ));
