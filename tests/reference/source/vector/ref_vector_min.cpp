#include "ref_vector.hpp"
#include <algorithm>
#include <limits>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Min(const qlm::Vector<mem_type>& src, float& dst)
	{
		dst = std::numeric_limits<float>::max();
		for (int l = 0; l < src.Length(); l++)
		{
			dst = std::min(dst, src.Get(l));
		}
	}

	template void test::Min<qlm::MemType::CPU>(const VectorCPU&, float&);
	template void test::Min<qlm::MemType::UM>(const VectorUM&, float&);
}
