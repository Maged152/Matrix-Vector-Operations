#include "vector_processor/VectorProcessor_Activationfunction.hpp"

namespace qlm
{
    template <MemType mem_type>
    void Activation(const Vector<mem_type>& input, Vector<mem_type>& output, const ActivationMode mode, cudaStream_t stream)
    {
    switch (mode)
    {
        case ActivationMode::STEP:       VectorProcessor_Activation<mem_type, OpStep>(input, output, stream);       break;
        case ActivationMode::LINEAR:     VectorProcessor_Activation<mem_type, OpLinear>(input, output, stream);     break;
        case ActivationMode::SIGMOID:    VectorProcessor_Activation<mem_type, OpSigmoid>(input, output, stream);    break;
        case ActivationMode::RELU:       VectorProcessor_Activation<mem_type, OpReLU>(input, output, stream);       break;
        case ActivationMode::TANH:       VectorProcessor_Activation<mem_type, OpTanh>(input, output, stream);       break;
        case ActivationMode::LEAKY_RELU: VectorProcessor_Activation<mem_type, OpLeakyReLU>(input, output, stream);  break;
        case ActivationMode::SWISH:      VectorProcessor_Activation<mem_type, OpSwish>(input, output, stream);      break;
        case ActivationMode::ELU:        VectorProcessor_Activation<mem_type, OpELU>(input, output, stream);        break;
        case ActivationMode::GELU:       VectorProcessor_Activation<mem_type, OpGELU>(input, output, stream);       break;
    }
}

    template void Activation<MemType::GPU>(const Vector<MemType::GPU>&, Vector<MemType::GPU>&, const qlm::ActivationMode, cudaStream_t);
    template void Activation<MemType::UM>(const Vector<MemType::UM>&, Vector<MemType::UM>&, const qlm::ActivationMode, cudaStream_t);
}