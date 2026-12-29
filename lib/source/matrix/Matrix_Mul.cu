#include "matrix_processor/MatrixProcessor_Elementwise.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Mul(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        MatrixProcessor_Elementwise<mem_type, OpMul>(src0, src1, dst, stream);
    }

    template void Mul<MemType::GPU>(const Matrix<MemType::GPU>&, const Matrix<MemType::GPU>&, Matrix<MemType::GPU>&, cudaStream_t);
    template void Mul<MemType::UM>(const Matrix<MemType::UM>&, const Matrix<MemType::UM>&, Matrix<MemType::UM>&, cudaStream_t);

    template<MemType mem_type>
    void Mul(const Matrix<mem_type>& in, const Array<1, mem_type>& val, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        MatrixProcessor_Elementwise<mem_type, OpMul>(in, val, dst, stream);
    }

    template void Mul<MemType::GPU>(const Matrix<MemType::GPU>&, const Array<1, MemType::GPU>&, Matrix<MemType::GPU>&, cudaStream_t);
    template void Mul<MemType::UM>(const Matrix<MemType::UM>&, const Array<1, MemType::UM>&, Matrix<MemType::UM>&, cudaStream_t);
}
