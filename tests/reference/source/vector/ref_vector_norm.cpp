#include "ref_vector.hpp"
#include <algorithm>
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Norm(const qlm::Vector<mem_type>& src, float& dst, const qlm::Norm_t norm)
	{
		const int len = src.Length();
		double result = 0.0;

		switch (norm)
		{
		case qlm::Norm_t::L1_NORM:
			for (int i = 0; i < len; i++)
			{
				result += std::fabs(static_cast<double>(src.Get(i)));
			}
			break;
		case qlm::Norm_t::L2_NORM:
			for (int i = 0; i < len; i++)
			{
				const double value = static_cast<double>(src.Get(i));
				result += value * value;
			}
			result = std::sqrt(result);
			break;
		case qlm::Norm_t::INF_NORM:
			for (int i = 0; i < len; i++)
			{
				const double value = std::fabs(static_cast<double>(src.Get(i)));
				result = std::max(result, value);
			}
			break;
		}

		dst = static_cast<float>(result);
	}

	template void test::Norm<qlm::MemType::CPU>(const VectorCPU&, float&, const qlm::Norm_t);
	template void test::Norm<qlm::MemType::UM>(const VectorUM&, float&, const qlm::Norm_t);
}
