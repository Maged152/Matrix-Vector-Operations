#include "vector_processor/VectorProcessor_Elementwise.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Div(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Vector<mem_type>& dst, cudaStream_t stream)
	{
        VectorProcessor_Elementwise<mem_type, OpDiv>(src0, src1, dst, stream);
	}

    template void Div<MemType::GPU>(const Vector<MemType::GPU>&, const Vector<MemType::GPU>&, Vector<MemType::GPU>&, cudaStream_t);
    template void Div<MemType::UM>(const Vector<MemType::UM>&, const Vector<MemType::UM>&, Vector<MemType::UM>&, cudaStream_t);

    template<MemType mem_type>
    void Div(const Vector<mem_type>& in, const Array<1, mem_type>& val, Vector<mem_type>& dst, cudaStream_t stream)
	{
        VectorProcessor_Elementwise<mem_type, OpDiv>(in, val, dst, stream);
	}

    template void Div<MemType::GPU>(const Vector<MemType::GPU>&, const Array<1, MemType::GPU>&, Vector<MemType::GPU>&, cudaStream_t);
    template void Div<MemType::UM>(const Vector<MemType::UM>&, const Array<1, MemType::UM>&, Vector<MemType::UM>&, cudaStream_t);
}