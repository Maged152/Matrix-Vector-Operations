#include "ref_matrix.hpp"

namespace test
{
    template<qlm::MemType mem_type>
    void Zeros(qlm::Matrix<mem_type>& dst)
    {
        for (int r = 0; r < dst.Rows(); r++)
        {
            for (int c = 0; c < dst.Columns(); c++)
            {
                dst.Set(r, c, 0.0f);
            }
        }
    }

    template void Zeros<qlm::MemType::CPU>(MatrixCPU&);
    template void Zeros<qlm::MemType::UM>(MatrixUM&);
}
