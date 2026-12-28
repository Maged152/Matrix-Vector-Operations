#pragma once

#include "matrix.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Conv(const Matrix<mem_type>& input, const Matrix<mem_type>& kernel, Matrix<mem_type>& output, const qlm::ConvMode mode, cudaStream_t stream = 0);
    
}
