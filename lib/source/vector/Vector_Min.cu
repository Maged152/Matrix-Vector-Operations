#include "vector_processor/VectorProcessor_Reduction.hpp"
#include <limits>

namespace qlm
{
    template<MemType mem_type>
    void Min(const Vector<mem_type>& src, Array<1, mem_type>& dst, cudaStream_t stream)
    {
        const float identity = std::numeric_limits<float>::max();
        qlm::SetMemory(dst.Data(), 1, identity, mem_type, stream);
        VectorProcessor_Reduction<mem_type, qlm::ReductionMin>(src, dst, identity, stream);
    }

    template void Min<MemType::GPU>(const Vector<MemType::GPU>&, Array<1, MemType::GPU>&, cudaStream_t);
    template void Min<MemType::UM>(const Vector<MemType::UM>&, Array<1, MemType::UM>&, cudaStream_t);
}
