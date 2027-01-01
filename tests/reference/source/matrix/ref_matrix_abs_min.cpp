#include "ref_matrix.hpp"
#include <algorithm>
#include <cmath>

namespace test
{
    template<qlm::MemType mem_type>
    void AbsMin(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst)
    {
        for (int r = 0; r < src0.Rows(); r++)
        {
            for (int c = 0; c < src0.Columns(); c++)
            {
                dst.Set(r, c, std::min(std::fabs(src0.Get(r, c)), std::fabs(src1.Get(r, c))));
            }
        }
    }

    template void AbsMin<qlm::MemType::CPU>(const MatrixCPU&, const MatrixCPU&, MatrixCPU&);
    template void AbsMin<qlm::MemType::UM>(const MatrixUM&, const MatrixUM&, MatrixUM&);
}
