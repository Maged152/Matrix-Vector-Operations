#include "ref_matrix.hpp"

namespace test
{
    template<qlm::MemType mem_type>
    void Dot(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst)
    {
        for (int r = 0; r < src0.Rows(); r++)
        {
            for (int c = 0; c < src1.Columns(); c++)
            {
                float sum = 0.0f;

                for (int e = 0; e < src0.Columns(); e++)
                {
                    sum += src0.Get(r, e) * src1.Get(e, c);
                }

                dst.Set(r, c, sum);
            }
        }
    }

    template void Dot<qlm::MemType::CPU>(const MatrixCPU&, const MatrixCPU&, MatrixCPU&);
    template void Dot<qlm::MemType::UM>(const MatrixUM&, const MatrixUM&, MatrixUM&);
}
