#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Sum(const qlm::Vector<mem_type>& src, float& dst)
	{
		// Accumulate in double so the reference is not dominated by sequential
		// float rounding error on large vectors.
		double sum = 0.0;
		for (int l = 0; l < src.Length(); l++)
		{
			sum += static_cast<double>(src.Get(l));
		}
		dst = static_cast<float>(sum);
	}

	template void test::Sum<qlm::MemType::CPU>(const VectorCPU&, float&);	
	template void test::Sum<qlm::MemType::UM>(const VectorUM&, float&);
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////

}
