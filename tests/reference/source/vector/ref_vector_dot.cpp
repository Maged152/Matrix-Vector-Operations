#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Dot(const qlm::Vector<mem_type>& src0, const qlm::Vector<mem_type>& src1, float& dst)
	{
		const int len = std::min(src0.Length(), src1.Length());
		double sum = 0.0;
		for (int l = 0; l < len; l++)
		{
			sum += static_cast<double>(src0.Get(l)) * static_cast<double>(src1.Get(l));
		}
		dst = static_cast<float>(sum);
	}

	template void test::Dot<qlm::MemType::CPU>(const VectorCPU&, const VectorCPU&, float&);	
	template void test::Dot<qlm::MemType::UM>(const VectorUM&, const VectorUM&, float&);
}
