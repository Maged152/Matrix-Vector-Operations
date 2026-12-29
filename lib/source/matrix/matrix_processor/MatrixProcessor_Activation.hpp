#pragma once

#include "matrix_vector_op.hpp"
#include <stdexcept>

namespace qlm
{
    // ---- Generic matrix activation kernel ----
    template<auto Op>
    __global__ void MatrixActivation_Cuda(const float* in, const int in_stride,
                                          float* out, const int out_stride,
                                          const int cols, const int rows)
    {
        const int r = blockIdx.y * blockDim.y + threadIdx.y;
        const int c = blockIdx.x * blockDim.x + threadIdx.x;

        // Check bounds
        if (r >= rows || c >= cols) return;

        const int idx_in = r * in_stride + c;
        const int idx_out = r * out_stride + c;

        out[idx_out] = Op(in[idx_in]);
    }

    // ---- Generic host-side activation dispatcher ----
    template<MemType mem_type, auto Op>
    static inline void MatrixProcessor_Activation(const Matrix<mem_type>& src, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        const int rows = src.Rows();
        const int cols = src.Columns();

        if (dst.Rows() != rows || dst.Columns() != cols)
            throw std::invalid_argument("Output matrix dimensions must match.");

        if (rows == 0 || cols == 0)
            return;

        const int src_stride = src.Stride();
        const int dst_stride = dst.Stride();

        const int num_blocks_x = (cols + qlm::block_x_size - 1) / qlm::block_x_size;
        const int num_blocks_y = (rows + qlm::block_y_size - 1) / qlm::block_y_size;

        const dim3 block(qlm::block_x_size, qlm::block_y_size);
        const dim3 grid(num_blocks_x, num_blocks_y);

        MatrixActivation_Cuda<Op><<<grid, block, 0, stream>>>(src.Data(), src_stride, dst.Data(), dst_stride, cols, rows);
    }
}
