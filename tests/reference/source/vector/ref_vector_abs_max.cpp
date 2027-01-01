#include "ref_vector.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace test
{
	template<qlm::MemType mem_type>
	void test::AbsMax(const qlm::Vector<mem_type>& src, float& dst)
	{
		dst = std::numeric_limits<float>::lowest();
		for (int l = 0; l < src.Length(); l++)
		{
			dst = std::max(dst, std::fabs(src.Get(l)));
		}
	}

	template void test::AbsMax<qlm::MemType::CPU>(const VectorCPU&, float&);
	template void test::AbsMax<qlm::MemType::UM>(const VectorUM&, float&);
}
