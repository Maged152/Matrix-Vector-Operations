#include "matrix_processor/MatrixProcessor_Activation.hpp"

namespace qlm
{
    template <MemType mem_type>
    void Activation(const Matrix<mem_type>& input, Matrix<mem_type>& output, const ActivationMode mode, cudaStream_t stream)
    {
        switch (mode)
        {
            case ActivationMode::STEP:       MatrixProcessor_Activation<mem_type, OpStep>(input, output, stream);       break;
            case ActivationMode::LINEAR:     MatrixProcessor_Activation<mem_type, OpLinear>(input, output, stream);     break;
            case ActivationMode::SIGMOID:    MatrixProcessor_Activation<mem_type, OpSigmoid>(input, output, stream);    break;
            case ActivationMode::RELU:       MatrixProcessor_Activation<mem_type, OpReLU>(input, output, stream);       break;
            case ActivationMode::TANH:       MatrixProcessor_Activation<mem_type, OpTanh>(input, output, stream);       break;
            case ActivationMode::LEAKY_RELU: MatrixProcessor_Activation<mem_type, OpLeakyReLU>(input, output, stream);  break;
            case ActivationMode::SWISH:      MatrixProcessor_Activation<mem_type, OpSwish>(input, output, stream);      break;
            case ActivationMode::ELU:        MatrixProcessor_Activation<mem_type, OpELU>(input, output, stream);        break;
            case ActivationMode::GELU:       MatrixProcessor_Activation<mem_type, OpGELU>(input, output, stream);       break;
        }
    }

    template void Activation<MemType::GPU>(const Matrix<MemType::GPU>&, Matrix<MemType::GPU>&, const qlm::ActivationMode, cudaStream_t);
    template void Activation<MemType::UM>(const Matrix<MemType::UM>&, Matrix<MemType::UM>&, const qlm::ActivationMode, cudaStream_t);
}
