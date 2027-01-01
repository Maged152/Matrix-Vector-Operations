#include "ref_vector.hpp"
#include <algorithm>
#include <limits>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Max(const qlm::Vector<mem_type>& src, float& dst)
	{
		dst = std::numeric_limits<float>::lowest();
		for (int l = 0; l < src.Length(); l++)
		{
			dst = std::max(dst, src.Get(l));
		}
	}

	template void test::Max<qlm::MemType::CPU>(const VectorCPU&, float&);
	template void test::Max<qlm::MemType::UM>(const VectorUM&, float&);
}
