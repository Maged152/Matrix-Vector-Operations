#include "ref_vector.hpp"
#include <numbers>
#include <cmath>

namespace test
{
	template<qlm::MemType mem_type>
	void test::FMAdd(const qlm::Vector<mem_type>& src0, const qlm::Vector<mem_type>& src1, const qlm::Vector<mem_type>& src2, qlm::Vector<mem_type>& dst)
	{
		const int len = std::min(std::min(src0.Length(), src1.Length()), src2.Length());
		for (int l = 0; l < len; l++)
		{
			const float res = std::fma(src0.Get(l), src1.Get(l), src2.Get(l));
			dst.Set(l, res);
		}
	}

	template void test::FMAdd<qlm::MemType::CPU>(const VectorCPU&, const VectorCPU&, const VectorCPU&, VectorCPU&);
	template void test::FMAdd<qlm::MemType::UM>(const VectorUM&, const VectorUM&, const VectorUM&, VectorUM&);
}
