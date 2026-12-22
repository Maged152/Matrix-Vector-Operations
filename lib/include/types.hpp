#pragma once
#include <cuda_runtime.h>
namespace qlm
{
	enum class MemType
	{
		CPU,
		GPU,
		UM,
		PINNED
	};

	enum class BroadCast
	{
		BROAD_CAST_ROW,
		BROAD_CAST_COLUMN
	};

	enum class Norm_t
	{
		L1_NORM,
		L2_NORM,
		INF_NORM
	};

	enum class ConvMode
	{
		VALID,
		SAME,
		FULL
	};

	enum class ActivationMode
	{
		STEP,
		LINEAR,
		SIGMOID,
		RELU,
		TANH,
		LEAKY_RELU,
		SWISH,
		ELU,
		GELU
	};
}