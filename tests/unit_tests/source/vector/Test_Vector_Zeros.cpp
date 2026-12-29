#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

struct VectorZeros : ::testing::TestWithParam<int>
{};

TEST_P(VectorZeros, Test_VectorZeros)
{
    constexpr float threshold = 0.0f;
    const int length = GetParam();

    test::PrintParameter(length, "length");

    qlm::Vector<qlm::MemType::UM> dst_cpu{ length };
    qlm::Vector<qlm::MemType::UM> dst_gpu{ length };

    test::SetValues(dst_cpu, 1.0f);
    test::Zeros(dst_cpu);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    qlm::SetMemory(dst_gpu.Data(), static_cast<std::size_t>(length), 1.0f, qlm::MemType::UM, stream);
    dst_gpu.Zeros(stream);
    cudaStreamSynchronize(stream);

    bool res = test::TestCompare(dst_cpu, dst_gpu, threshold);
    EXPECT_EQ(res, true);

    cudaStreamDestroy(stream);
}

INSTANTIATE_TEST_CASE_P(
    Test_VectorZeros, VectorZeros,
    ::testing::Values(7, 100, 5000, 200000));
