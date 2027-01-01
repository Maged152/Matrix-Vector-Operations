#include "ref_vector.hpp"
#include <algorithm>

namespace test
{
    template<qlm::MemType mem_type>
    void test::Max(const qlm::Vector<mem_type>& src0, const qlm::Vector<mem_type>& src1, qlm::Vector<mem_type>& dst)
    {
        const int len = std::min(src0.Length(), src1.Length());
        for (int l = 0; l < len; l++)
        {
            const float res = std::max(src0.Get(l), src1.Get(l));
            dst.Set(l, res);
        }
    }

    template void test::Max<qlm::MemType::CPU>(const VectorCPU&, const VectorCPU&, VectorCPU&);
    template void test::Max<qlm::MemType::UM>(const VectorUM&, const VectorUM&, VectorUM&);
}
