#pragma once

#include "matrix_vector_op.hpp"
#include <cmath>

namespace qlm
{
    // ---- Atomic floating-point max helper ----
    __device__ __forceinline__ float AtomicMaxFloatFast(float* const addr, const float val)
    {
        if (!signbit(val))
        {
            return __int_as_float(atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val)));
        }
        return __uint_as_float(atomicMin(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val)));
    }

    __device__ __forceinline__ float AtomicMinFloatFast(float* const addr, const float val)
    {
        if (!signbit(val))
        {
            return __int_as_float(atomicMin(reinterpret_cast<int*>(addr), __float_as_int(val)));
        }
        return __uint_as_float(atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val)));
    }

    // ---- Reduction operation traits ----
    struct ReductionAdd
    {
        __device__ __forceinline__ static float Transform(const float value)
        {
            return value;
        }

        __device__ __forceinline__ static float Combine(const float a, const float b)
        {
            return OpAdd(a, b);
        }

        __device__ __forceinline__ static void Atomic(float* const addr, const float value)
        {
            atomicAdd(addr, value);
        }
    };

    struct ReductionMax
    {
        __device__ __forceinline__ static float Transform(const float value)
        {
            return value;
        }

        __device__ __forceinline__ static float Combine(const float a, const float b)
        {
            return OpMax(a, b);
        }

        __device__ __forceinline__ static void Atomic(float* const addr, const float value)
        {
            (void)AtomicMaxFloatFast(addr, value);
        }
    };

    struct ReductionMin
    {
        __device__ __forceinline__ static float Transform(const float value)
        {
            return value;
        }

        __device__ __forceinline__ static float Combine(const float a, const float b)
        {
            return OpMin(a, b);
        }

        __device__ __forceinline__ static void Atomic(float* const addr, const float value)
        {
            (void)AtomicMinFloatFast(addr, value);
        }
    };

    struct ReductionAbsMax
    {
        __device__ __forceinline__ static float Transform(const float value)
        {
            return OpAbs(value);
        }

        __device__ __forceinline__ static float Combine(const float a, const float b)
        {
            return OpMax(a, b);
        }

        __device__ __forceinline__ static void Atomic(float* const addr, const float value)
        {
            (void)__int_as_float(atomicMax(reinterpret_cast<int*>(addr), __float_as_int(value)));
        }
    };

    struct ReductionAbsMin
    {
        __device__ __forceinline__ static float Transform(const float value)
        {
            return OpAbs(value);
        }

        __device__ __forceinline__ static float Combine(const float a, const float b)
        {
            return OpMin(a, b);
        }

        __device__ __forceinline__ static void Atomic(float* const addr, const float value)
        {
            (void)__uint_as_float(atomicMin(reinterpret_cast<unsigned int*>(addr), __float_as_uint(value)));
        }
    };

    // ---- Generic reduction kernel ----
    template<typename Reducer>
    __global__ void VectorReduction_Cuda(const float* in, const int length, float* result, const float identity)
    {
        const int tid = threadIdx.x;
        const int gid = blockIdx.x * blockDim.x * 2 + tid;

        __shared__ float partial_result[qlm::block_size];

        // Load elements and combine the first pair of reduction inputs.
        const float first_element = (gid < length) ? Reducer::Transform(in[gid]) : identity;
        const float second_element = (gid + blockDim.x < length) ? Reducer::Transform(in[gid + blockDim.x]) : identity;
        partial_result[tid] = Reducer::Combine(first_element, second_element);
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                partial_result[tid] = Reducer::Combine(partial_result[tid], partial_result[tid + s]);
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            Reducer::Atomic(result, partial_result[0]);
        }
    }

    template<MemType mem_type, typename Reducer>
    static inline void VectorProcessor_Reduction(const Vector<mem_type>& src, Array<1, mem_type>& result,
                                                 const float identity, cudaStream_t stream)
    {
        const int length = src.Length();
        if (length <= 0)
        {
            return;
        }
        const int num_blocks = (length + (qlm::block_size * 2) - 1) / (qlm::block_size * 2);
        VectorReduction_Cuda<Reducer><<<num_blocks, qlm::block_size, 0, stream>>>(src.Data(), length, result.Data(), identity);
    }
}
