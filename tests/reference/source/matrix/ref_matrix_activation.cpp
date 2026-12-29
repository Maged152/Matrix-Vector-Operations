#include "ref_matrix.hpp"
#include <cmath>

namespace test
{
    template<qlm::MemType mem_type>
    void Activation(const qlm::Matrix<mem_type>& input, qlm::Matrix<mem_type>& output, const qlm::ActivationMode mode)
    {
        for (int r = 0; r < input.Rows(); r++)
        {
            for (int c = 0; c < input.Columns(); c++)
            {
                const float in = input.Get(r, c);
                float res = 0.0f;

                switch (mode)
                {
                case qlm::ActivationMode::STEP:
                    res = in > 0.0f ? 1.0f : 0.0f;
                    break;
                case qlm::ActivationMode::LINEAR:
                    res = in;
                    break;
                case qlm::ActivationMode::SIGMOID:
                    res = 1.0f / (1.0f + std::exp(-in));
                    break;
                case qlm::ActivationMode::RELU:
                    res = in > 0.0f ? in : 0.0f;
                    break;
                case qlm::ActivationMode::TANH:
                    res = std::tanh(in);
                    break;
                case qlm::ActivationMode::LEAKY_RELU:
                    res = in > 0.0f ? in : 0.01f * in;
                    break;
                case qlm::ActivationMode::SWISH:
                    res = in / (1.0f + std::exp(-in));
                    break;
                case qlm::ActivationMode::ELU:
                    res = in > 0.0f ? in : (std::exp(in) - 1.0f);
                    break;
                case qlm::ActivationMode::GELU:
                {
                    const float c_gelu = 0.7978845608f; // sqrt(2/pi)
                    res = 0.5f * in * (1.0f + std::tanh(c_gelu * (in + 0.044715f * in * in * in)));
                    break;
                }
                }

                output.Set(r, c, res);
            }
        }
    }

    template void Activation<qlm::MemType::CPU>(const MatrixCPU&, MatrixCPU&, const qlm::ActivationMode);
    template void Activation<qlm::MemType::UM>(const MatrixUM&, MatrixUM&, const qlm::ActivationMode);
}
