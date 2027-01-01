#pragma once

#include "array.hpp"


namespace qlm
{
    template<MemType mem_type>
    void Dot(const Vector<mem_type>& src0, const Vector<mem_type>& src1, Array<1, mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Sum(const Vector<mem_type>& src, Array<1, mem_type>& result, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Norm(const Vector<mem_type>& src, Array<1, mem_type>& dst, const Norm_t norm, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Min(const Vector<mem_type>& src, Array<1, mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Max(const Vector<mem_type>& src, Array<1, mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void AbsMin(const Vector<mem_type>& src, Array<1, mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void AbsMax(const Vector<mem_type>& src, Array<1, mem_type>& dst, cudaStream_t stream = 0);
}
