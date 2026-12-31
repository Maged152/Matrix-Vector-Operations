#include "vector_processor/VectorProcessor_Elementwise.hpp"

namespace qlm
{
    template <MemType mem_type>
    void FMAdd(const Vector<mem_type> &src0, const Vector<mem_type> &src1, const Vector<mem_type> &src2, Vector<mem_type> &dst, cudaStream_t stream)
    {
        VectorProcessor_Elementwise<mem_type, OpFMAdd>(src0, src1, src2, dst, stream);
    }

    template void FMAdd<MemType::GPU>(const Vector<MemType::GPU>&, const Vector<MemType::GPU>&, const Vector<MemType::GPU>&, Vector<MemType::GPU>&, cudaStream_t);
    template void FMAdd<MemType::UM>(const Vector<MemType::UM>&, const Vector<MemType::UM>&, const Vector<MemType::UM>&, Vector<MemType::UM>&, cudaStream_t);
}