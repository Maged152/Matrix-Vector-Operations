#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct VectorAbsMinElementwise : ::testing::TestWithParam<std::tuple<
    int,   // length
    float, // min value
    float  // max value
    >>
{};


TEST_P(VectorAbsMinElementwise, Test_VectorAbsMinElementwise)
{
    constexpr float threshold = 0.0f;
    auto& [length, min_val, max_val] = GetParam();

    test::PrintParameter(length, "length");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");

    qlm::Timer<qlm::usec> timer_cpu;
    qlm::Timer<qlm::usec> timer_gpu;

    qlm::Vector<qlm::MemType::UM> src1{ length };
    qlm::Vector<qlm::MemType::UM> src2{ length };
    qlm::Vector<qlm::MemType::UM> dst_cpu{ length };
    qlm::Vector<qlm::MemType::UM> dst_gpu{ length };

    src1.RandomInit(min_val, max_val);
    src2.RandomInit(min_val, max_val);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    timer_cpu.Start();
    test::AbsMin(src1, src2, dst_cpu);
    timer_cpu.End();

    timer_gpu.Start();
    qlm::AbsMin(src1, src2, dst_gpu, stream);
    cudaStreamSynchronize(stream);
    timer_gpu.End();

    test::PrintTime(timer_cpu, timer_gpu);

    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}


INSTANTIATE_TEST_CASE_P(
    Test_VectorAbsMinElementwise, VectorAbsMinElementwise,
    ::testing::Combine(
        ::testing::Values(7, 100, 5000, 20000, 200000, 2000000),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f)
    ));
