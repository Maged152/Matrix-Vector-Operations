#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

struct VectorSetValues : ::testing::TestWithParam<std::tuple<
    int,   // length
    float  // value
    >>
{};

TEST_P(VectorSetValues, Test_VectorSetValues)
{
    constexpr float threshold = 0.0f;
    auto& [length, value] = GetParam();

    test::PrintParameter(length, "length");
    test::PrintParameter(value, "value");

    qlm::Vector<qlm::MemType::UM> dst_cpu{ length };
    qlm::Vector<qlm::MemType::UM> dst_gpu{ length };

    test::SetValues(dst_cpu, 9.0f);
    test::SetValues(dst_cpu, value);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::SetMemory(dst_gpu.Data(), static_cast<std::size_t>(length), 9.0f, qlm::MemType::UM, stream);
    dst_gpu.SetValues(value, stream);
    cudaStreamSynchronize(stream);

    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

INSTANTIATE_TEST_CASE_P(
    Test_VectorSetValues, VectorSetValues,
    ::testing::Combine(
        ::testing::Values(7, 100, 5000, 200000),
        ::testing::Values(-2.5f, 0.0f, 5.0f)));
