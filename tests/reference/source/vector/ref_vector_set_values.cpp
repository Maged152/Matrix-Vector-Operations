#include "ref_vector.hpp"

namespace test
{
    template<qlm::MemType mem_type>
    void SetValues(qlm::Vector<mem_type>& dst, const float value)
    {
        for (int i = 0; i < dst.Length(); i++)
        {
            dst.Set(i, value);
        }
    }

    template void SetValues<qlm::MemType::CPU>(qlm::Vector<qlm::MemType::CPU>&, const float);
    template void SetValues<qlm::MemType::UM>(qlm::Vector<qlm::MemType::UM>&, const float);
}
