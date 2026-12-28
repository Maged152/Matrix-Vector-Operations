#pragma once

#include "matrix.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Dot(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);
    
}
