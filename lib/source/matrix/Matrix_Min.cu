#include "matrix_processor/MatrixProcessor_Elementwise.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Min(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        MatrixProcessor_Elementwise<mem_type, OpMin>(src0, src1, dst, stream);
    }

    template void Min<MemType::GPU>(const Matrix<MemType::GPU>&, const Matrix<MemType::GPU>&, Matrix<MemType::GPU>&, cudaStream_t);
    template void Min<MemType::UM>(const Matrix<MemType::UM>&, const Matrix<MemType::UM>&, Matrix<MemType::UM>&, cudaStream_t);
}
