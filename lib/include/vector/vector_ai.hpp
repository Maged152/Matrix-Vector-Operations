#pragma once
#include "vector.hpp"

namespace qlm
{
    template<MemType mem_type>
    void Activation(const Vector<mem_type>& input, Vector<mem_type>& output, const qlm::ActivationMode mode);
    
}