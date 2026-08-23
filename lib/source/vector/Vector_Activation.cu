#include "vector_processor/VectorProcessor_Activationfunction.hpp"

namespace qlm
{
   template <MemType mem_type>
    void Activation(const Vector<mem_type>& input, Vector<mem_type>& output, const ActivationMode mode)
    {
    switch (mode)
    {
        case ActivationMode::STEP:       VectorProcessor_Activation<mem_type, OpStep>(input, output);       break;
        case ActivationMode::LINEAR:     VectorProcessor_Activation<mem_type, OpLinear>(input, output);     break;
        case ActivationMode::SIGMOID:    VectorProcessor_Activation<mem_type, OpSigmoid>(input, output);    break;
        case ActivationMode::RELU:       VectorProcessor_Activation<mem_type, OpReLU>(input, output);       break;
        case ActivationMode::TANH:       VectorProcessor_Activation<mem_type, OpTanh>(input, output);       break;
        case ActivationMode::LEAKY_RELU: VectorProcessor_Activation<mem_type, OpLeakyReLU>(input, output);  break;
        case ActivationMode::SWISH:      VectorProcessor_Activation<mem_type, OpSwish>(input, output);      break;
        case ActivationMode::ELU:        VectorProcessor_Activation<mem_type, OpELU>(input, output);        break;
        case ActivationMode::GELU:       VectorProcessor_Activation<mem_type, OpGELU>(input, output);       break;
    }
}

    template void Activation<MemType::MEM_GPU>(const Vector<MemType::MEM_GPU>&, Vector<MemType::MEM_GPU>&, const qlm::ActivationMode);
    template void Activation<MemType::MEM_UM>(const Vector<MemType::MEM_UM>&, Vector<MemType::MEM_UM>&, const qlm::ActivationMode);
}