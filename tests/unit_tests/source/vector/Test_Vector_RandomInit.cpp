#include "test_helper.hpp"
#include "matrix_vector_op.hpp"
#include "reference.hpp"

#include <cstddef>
#include <vector>

TEST(VectorRandomInit, Test_VectorRandomInit)
{
    constexpr int length = 1000000;
    constexpr float min_value = -1.0f;
    constexpr float max_value = 1.0f;
    constexpr unsigned long long seed = 42;
    constexpr double threshold = 0.02;

    test::PrintParameter(length, "length");
    test::PrintParameter(min_value, "min_value");
    test::PrintParameter(max_value, "max_value");
    test::PrintParameter(seed, "seed");
    test::PrintParameter(threshold, "threshold");

    qlm::Vector<qlm::MemType::CPU> cpu_vector{ length };
    qlm::Vector<qlm::MemType::GPU> gpu_vector{ length };

    cpu_vector.RandomInit(min_value, max_value, seed);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    gpu_vector.RandomInit(min_value, max_value, seed, stream);
    cudaStreamSynchronize(stream);

    const std::size_t count = static_cast<std::size_t>(length);
    std::vector<float> gpu_host(count, 0.0f);
    qlm::CopyMemory(gpu_host.data(), gpu_vector.Data(), count, qlm::MemType::CPU, qlm::MemType::GPU);

    EXPECT_TRUE(test::CheckRandom(cpu_vector.Data(), count, min_value, max_value, threshold));
    EXPECT_TRUE(test::CheckRandom(gpu_host, min_value, max_value, threshold));

    cudaStreamDestroy(stream);
}
