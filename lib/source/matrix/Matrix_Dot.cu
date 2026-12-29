#include "matrix_vector_op.hpp"

namespace qlm
{
    constexpr int tile_size = block_x_size;

    __global__ void MatrixDot_Cuda(const float* src0, const float* src1, float* dst,
                                   const int d0, const int d1, const int d2,
                                   const int src0_stride, const int src1_stride, const int dst_stride)
    {
        const int thread_row = threadIdx.y;
        const int thread_col = threadIdx.x;
        const int row = blockIdx.y * blockDim.y + thread_row;
        const int col = blockIdx.x * blockDim.x + thread_col;

        __shared__ float shared_src0[tile_size][tile_size];
        __shared__ float shared_src1[tile_size][tile_size];

        float sum = 0.0f;

        // Loop over tiles
        int num_tiles = (d1 + tile_size - 1) / tile_size;
        for (int t = 0; t < num_tiles; ++t)
        {
            shared_src0[thread_row][thread_col] = 0.0f;
            shared_src1[thread_row][thread_col] = 0.0f;

            int tiled_col = t * tile_size + thread_col;
            int tiled_row = t * tile_size + thread_row;

            // Load tile from src0
            if (row < d0 && tiled_col < d1)
                shared_src0[thread_row][thread_col] = src0[row * src0_stride + tiled_col];

            // Load tile from src1
            if (tiled_row < d1 && col < d2)
                shared_src1[thread_row][thread_col] = src1[tiled_row * src1_stride + col];

            __syncthreads();

            // Compute partial sum for this tile
            for (int k = 0; k < tile_size; ++k)
                sum += shared_src0[thread_row][k] * shared_src1[k][thread_col];

            __syncthreads();
        }

        // Write result
        if (row < d0 && col < d2)
            dst[row * dst_stride + col] = sum;
    }

    template<MemType mem_type>
    void Dot(const Matrix<mem_type>& src0, const Matrix<mem_type>& src1, Matrix<mem_type>& dst, cudaStream_t stream)
    {
        dim3 block_dim(tile_size, tile_size);
        dim3 num_blocks((src1.Columns() + block_dim.x - 1) / block_dim.x, (src0.Rows() + block_dim.y - 1) / block_dim.y);

        // Launch kernel
        MatrixDot_Cuda<<<num_blocks, block_dim, 0, stream>>>(
            src0.Data(), src1.Data(), dst.Data(),
            src0.Rows(), src0.Columns(), src1.Columns(),
            src0.Stride(), src1.Stride(), dst.Stride());
    }

    template void Dot<MemType::GPU>(const Matrix<MemType::GPU>&, const Matrix<MemType::GPU>&, Matrix<MemType::GPU>&, cudaStream_t);
    template void Dot<MemType::UM>(const Matrix<MemType::UM>&, const Matrix<MemType::UM>&, Matrix<MemType::UM>&, cudaStream_t);
} // namespace qlm
