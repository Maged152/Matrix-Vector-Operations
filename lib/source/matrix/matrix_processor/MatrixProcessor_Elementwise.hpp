#pragma once

#include "matrix_vector_op.hpp"
#include <stdexcept>

namespace qlm
{
    // ---- Generic matrix elementwise kernel ----
    template<auto Op>
    __global__ void MatrixElementwise_Cuda(const float* in0, const int stride0,
                                           const float* in1, const int stride1,
                                           float* out, const int stride_out,
                                           const int cols, const int rows)
    {
        const int r = blockIdx.y * blockDim.y + threadIdx.y;
        const int c = blockIdx.x * blockDim.x + threadIdx.x;

        // Check bounds
        if (r >= rows || c >= cols) return;

        const int idx0 = r * stride0 + c;
        const int idx1 = r * stride1 + c;
        const int idx_out = r * stride_out + c;

        out[idx_out] = Op(in0[idx0], in1[idx1]);
    }

    // ---- Generic matrix-scalar elementwise kernel ----
    template<auto Op>
    __global__ void MatrixScalarElementwise_Cuda(const float* in, const int stride_in, const float val,
                                                 float* out, const int stride_out,
                                                 const int cols, const int rows)
    {
        const int r = blockIdx.y * blockDim.y + threadIdx.y;
        const int c = blockIdx.x * blockDim.x + threadIdx.x;

        // Check bounds
        if (r >= rows || c >= cols) return;

        const int idx_in = r * stride_in + c;
        const int idx_out = r * stride_out + c;

        out[idx_out] = Op(in[idx_in], val);
    }

    // ---- Generic host-side dispatcher ----
    template<MemType mem_type, auto Op>
    static inline void MatrixProcessor_Elementwise(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        const int rows = src0.Rows();
        const int cols = src0.Columns();

        if (src1.Rows() != rows || src1.Columns() != cols)
            throw std::invalid_argument("Matrix dimensions must match.");

        if (dst.Rows() != rows || dst.Columns() != cols)
            throw std::invalid_argument("Output matrix dimensions must match.");

        if (rows == 0 || cols == 0)
            return;

        const int src0_stride = src0.Stride();
        const int src1_stride = src1.Stride();
        const int dst_stride = dst.Stride();

        const int num_blocks_x = (cols + qlm::block_x_size - 1) / qlm::block_x_size;
        const int num_blocks_y = (rows + qlm::block_y_size - 1) / qlm::block_y_size;

        const dim3 block(qlm::block_x_size, qlm::block_y_size);
        const dim3 grid(num_blocks_x, num_blocks_y);

        MatrixElementwise_Cuda<Op><<<grid, block, 0, stream>>>(
            src0.Data(), src0_stride, src1.Data(), src1_stride,
            dst.Data(), dst_stride, cols, rows);
    }

    // ---- Generic host-side dispatcher (matrix-scalar) ----
    template<MemType mem_type, auto Op>
    static inline void MatrixProcessor_Elementwise(const Matrix<mem_type>& src, const Array<1, mem_type>& val, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        const int rows = src.Rows();
        const int cols = src.Columns();

        if (dst.Rows() != rows || dst.Columns() != cols)
            throw std::invalid_argument("Output matrix dimensions must match.");

        if (rows == 0 || cols == 0)
            return;

        const int src_stride = src.Stride();
        const int dst_stride = dst.Stride();
        const float scalar = val.Get(0);

        const int num_blocks_x = (cols + qlm::block_x_size - 1) / qlm::block_x_size;
        const int num_blocks_y = (rows + qlm::block_y_size - 1) / qlm::block_y_size;

        const dim3 block(qlm::block_x_size, qlm::block_y_size);
        const dim3 grid(num_blocks_x, num_blocks_y);

        MatrixScalarElementwise_Cuda<Op><<<grid, block, 0, stream>>>(src.Data(), src_stride, scalar, dst.Data(), dst_stride, cols, rows);
    }
}
