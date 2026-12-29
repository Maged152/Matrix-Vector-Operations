#pragma once

#include "matrix.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Activation(const Matrix<mem_type>& input, Matrix<mem_type>& output, const qlm::ActivationMode mode, cudaStream_t stream = 0);
    
}
