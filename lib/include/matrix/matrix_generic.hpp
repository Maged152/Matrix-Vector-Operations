#pragma once

#include "matrix.hpp"
#include "vector/array.hpp"

namespace qlm
{
    // matrix-matrix operations
    template<MemType mem_type>
    void Add(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Sub(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Mul(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Div(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Min(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Max(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void AbsMin(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void AbsMax(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    // matrix-scalar operations
    template<MemType mem_type>
    void Add(const Matrix<mem_type>& in, const Array<1, mem_type>& val, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Sub(const Matrix<mem_type>& in, const Array<1, mem_type>& val, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Mul(const Matrix<mem_type>& in, const Array<1, mem_type>& val, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Div(const Matrix<mem_type>& in, const Array<1, mem_type>& val, Matrix<mem_type>& dst, cudaStream_t stream = 0);

    template<MemType mem_type>
    void Dot(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream = 0);
    
}
