#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"


// Define the test parameters types
struct VectorNorm : ::testing::TestWithParam<std::tuple<
    int,          // length
    float,        // min value
    float,        // max value
    qlm::Norm_t   // norm type
    >>
{};


// Define a parameterized test case
TEST_P(VectorNorm, Test_VectorNorm)
{
    // extract the parameters
    auto& [length, min_val, max_val, norm] = GetParam();
    const float threshold = (norm == qlm::Norm_t::INF_NORM) ? 0.0f : 40.0f;

    // print the parameters
    test::PrintParameter(length, "length");
    test::PrintParameter(min_val, "min_val");
    test::PrintParameter(max_val, "max_val");
    test::PrintParameter(norm == qlm::Norm_t::L1_NORM ? "L1_NORM" : 
                                 qlm::Norm_t::L2_NORM == norm ? "L2_NORM" : "INF_NORM", "norm");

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
    test::Norm(src, dst_cpu, norm);
    timer_cpu.End();

    // run gpu code
    timer_gpu.Start();
    qlm::Norm(src, dst_gpu, norm, stream);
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
    Test_VectorNorm, VectorNorm,
    ::testing::Combine(
        ::testing::Values(7, 256, 5000, 20000, 200000, 2000000),
        ::testing::Values(0.0f, -100.0f),
        ::testing::Values(1.0f, 100.0f),
        ::testing::Values(
            qlm::Norm_t::L1_NORM,
            qlm::Norm_t::L2_NORM,
            qlm::Norm_t::INF_NORM
        )
    ));
