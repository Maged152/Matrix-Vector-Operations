#pragma once

#include <algorithm>
#include <thread_pool.hpp>
#include "device_utils.hpp"
#include "matrix/matrix.hpp"
#include "matrix/matrix_generic.hpp"
#include "matrix/matrix_image.hpp"
#include "matrix/matrix_ai.hpp"
#include "vector/vector_generic.hpp"
#include "vector/vector_dsp.hpp"
#include "vector/vector_ai.hpp"
#include "vector/vector_reduction.hpp"

#define USED_CONST_MEM_BYTES 16 * 1024 // 16 KB
