#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Mean(const qlm::Vector<mem_type>& src, float& dst)
	{
		dst = 0.0f;
		Sum(src, dst);
		dst /= src.Length();
	}

	template void test::Mean<qlm::MemType::CPU>(const VectorCPU&, float&);	
	template void test::Mean<qlm::MemType::UM>(const VectorUM&, float&);
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////

}
