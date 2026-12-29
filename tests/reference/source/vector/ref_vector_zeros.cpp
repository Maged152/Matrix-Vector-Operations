#include "ref_vector.hpp"

namespace test
{
    template<qlm::MemType mem_type>
    void Zeros(qlm::Vector<mem_type>& dst)
    {
        for (int i = 0; i < dst.Length(); i++)
        {
            dst.Set(i, 0.0f);
        }
    }

    template void Zeros<qlm::MemType::CPU>(qlm::Vector<qlm::MemType::CPU>&);
    template void Zeros<qlm::MemType::UM>(qlm::Vector<qlm::MemType::UM>&);
}
