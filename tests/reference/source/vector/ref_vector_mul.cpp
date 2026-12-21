#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::Mul(const qlm::Vector<mem_type>& src0, const qlm::Vector<mem_type>& src1, qlm::Vector<mem_type>& dst)
	{
		const int len =std::min(src0.Length(), src1.Length());
		for (int l = 0; l < len; l++)
		{
			const float res = src0.Get(l) * src1.Get(l);
			dst.Set(l, res);
		}
	}

	template void test::Mul<qlm::MemType::CPU>(const VectorCPU&, const VectorCPU&, VectorCPU&);	
	template void test::Mul<qlm::MemType::UM>(const VectorUM&, const VectorUM&, VectorUM&);
	///////////////////////////////////////////////////////////////////////////
	template<qlm::MemType mem_type>
	void test::Mul(const qlm::Vector<mem_type>& in, const float& val, qlm::Vector<mem_type>& dst)
	{
		for (int l = 0; l < in.Length(); l++)
		{
			const float res = in.Get(l) * val;
			dst.Set(l, res);
		}
	}

	template void test::Mul<qlm::MemType::CPU>(const VectorCPU&, const float&, VectorCPU&);	
	template void test::Mul<qlm::MemType::UM>(const VectorUM&, const float&, VectorUM&);
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////////////

}
