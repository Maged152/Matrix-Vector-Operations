#include "ref_matrix.hpp"

namespace test
{
    template<qlm::MemType mem_type>
    void SetValues(qlm::Matrix<mem_type>& dst, const float value)
    {
        for (int r = 0; r < dst.Rows(); r++)
        {
            for (int c = 0; c < dst.Columns(); c++)
            {
                dst.Set(r, c, value);
            }
        }
    }

    template void SetValues<qlm::MemType::CPU>(MatrixCPU&, const float);
    template void SetValues<qlm::MemType::UM>(MatrixUM&, const float);
}
