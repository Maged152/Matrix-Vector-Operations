#include "ref_vector.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace test
{
	template<qlm::MemType mem_type>
	void test::AbsMin(const qlm::Vector<mem_type>& src, float& dst)
	{
		dst = std::numeric_limits<float>::max();
		for (int l = 0; l < src.Length(); l++)
		{
			dst = std::min(dst, std::fabs(src.Get(l)));
		}
	}

	template void test::AbsMin<qlm::MemType::CPU>(const VectorCPU&, float&);
	template void test::AbsMin<qlm::MemType::UM>(const VectorUM&, float&);
}
