#include "vector_processor/VectorProcessor_Elementwise.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Max(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream)
    {
        VectorProcessor_Elementwise<mem_type, OpMax>(src0, src1, dst, stream);
    }

    template void Max<MemType::GPU>(const Vector<MemType::GPU>&, const Vector<MemType::GPU>&, Vector<MemType::GPU>&, cudaStream_t);
    template void Max<MemType::UM>(const Vector<MemType::UM>&, const Vector<MemType::UM>&, Vector<MemType::UM>&, cudaStream_t);
}
