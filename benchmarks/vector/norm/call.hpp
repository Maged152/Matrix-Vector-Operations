#pragma once

#include "matrix_vector_op.hpp"

namespace bench
{
    struct NormCase
    {
        const char* variant;
        const char* param;
        int length;
        qlm::Norm_t norm;
    };

    inline constexpr NormCase norm_l1{"L1_NORM", "", 10000000, qlm::Norm_t::L1_NORM};
    inline constexpr NormCase norm_l2{"L2_NORM", "", 10000000, qlm::Norm_t::L2_NORM};
    inline constexpr NormCase norm_inf{"INF_NORM", "", 10000000, qlm::Norm_t::INF_NORM};
}
