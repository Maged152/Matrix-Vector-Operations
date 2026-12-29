#include "ref_matrix.hpp"

namespace test
{
    template<qlm::MemType mem_type>
    void Sub(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst)
    {
        for (int r = 0; r < src0.Rows(); r++)
        {
            for (int c = 0; c < src0.Columns(); c++)
            {
                dst.Set(r, c, src0.Get(r, c) - src1.Get(r, c));
            }
        }
    }

    template void Sub<qlm::MemType::CPU>(const MatrixCPU&, const MatrixCPU&, MatrixCPU&);
    template void Sub<qlm::MemType::UM>(const MatrixUM&, const MatrixUM&, MatrixUM&);

    template<qlm::MemType mem_type>
    void Sub(const qlm::Matrix<mem_type>& src0, const float src, qlm::Matrix<mem_type>& dst)
    {
        for (int r = 0; r < src0.Rows(); r++)
        {
            for (int c = 0; c < src0.Columns(); c++)
            {
                dst.Set(r, c, src0.Get(r, c) - src);
            }
        }
    }

    template void Sub<qlm::MemType::CPU>(const MatrixCPU&, const float, MatrixCPU&);
    template void Sub<qlm::MemType::UM>(const MatrixUM&, const float, MatrixUM&);
}
