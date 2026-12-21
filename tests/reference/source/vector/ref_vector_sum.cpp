#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Sum(const qlm::Vector<mem_type>& src, float& dst)
	{
		dst = 0;
		for (int l = 0; l < src.Length(); l++)
		{
			dst += src.Get(l);
		}
	}

	template void test::Sum<qlm::MemType::CPU>(const VectorCPU&, float&);	
	template void test::Sum<qlm::MemType::UM>(const VectorUM&, float&);
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////

}
