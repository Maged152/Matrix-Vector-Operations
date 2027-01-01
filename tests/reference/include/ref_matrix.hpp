#pragma once

#include <limits>
#include "matrix/matrix.hpp"

namespace test
{
    using MatrixCPU = qlm::Matrix<qlm::MemType::CPU>;
    using MatrixUM = qlm::Matrix<qlm::MemType::UM>;

    // matrix-matrix operations
    template<qlm::MemType mem_type>
    void Add(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Sub(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Mul(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Div(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Min(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Max(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void AbsMin(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void AbsMax(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Dot(const qlm::Matrix<mem_type>& src0, const qlm::Matrix<mem_type>& src1, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Transpose(const qlm::Matrix<mem_type>& src, qlm::Matrix<mem_type>& dst);

    // matrix-scalar operations
    template<qlm::MemType mem_type>
    void Add(const qlm::Matrix<mem_type>& src0, const float src, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Sub(const qlm::Matrix<mem_type>& src0, const float src, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Mul(const qlm::Matrix<mem_type>& src0, const float src, qlm::Matrix<mem_type>& dst);

    template<qlm::MemType mem_type>
    void Div(const qlm::Matrix<mem_type>& src0, const float src, qlm::Matrix<mem_type>& dst);

    // activation
    template<qlm::MemType mem_type>
    void Activation(const qlm::Matrix<mem_type>& input, qlm::Matrix<mem_type>& output, const qlm::ActivationMode mode);

    // initialization operations
    template<qlm::MemType mem_type>
    void SetValues(qlm::Matrix<mem_type>& dst, const float value);

    // image processing operation
    template<qlm::MemType mem_type>
    void Conv(const qlm::Matrix<mem_type>& src, const qlm::Matrix<mem_type>& kernel, qlm::Matrix<mem_type>& dst, const qlm::ConvMode mode);
}
