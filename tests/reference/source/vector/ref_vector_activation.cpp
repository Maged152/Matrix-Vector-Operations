#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Activation(const qlm::Vector<mem_type>& input, qlm::Vector<mem_type>& output, const qlm::ActivationMode mode)
	{
		for (int l = 0; l < input.Length(); l++)
		{
			const float in = input.Get(l);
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
				const float c = 0.7978845608f; // sqrt(2/pi)
				res = 0.5f * in * (1.0f + std::tanh(c * (in + 0.044715f * in * in * in)));
				break;
			}
			}

			output.Set(l, res);
		}
	}

	template void test::Activation<qlm::MemType::CPU>(const VectorCPU&, VectorCPU&, const qlm::ActivationMode);
	template void test::Activation<qlm::MemType::UM>(const VectorUM&, VectorUM&, const qlm::ActivationMode);
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////

}
