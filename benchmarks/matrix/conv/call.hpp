#pragma once

#include "matrix_vector_op.hpp"

namespace bench
{
    struct ConvCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
        int kernel_rows;
        int kernel_cols;
        qlm::ConvMode mode;
    };

    inline constexpr ConvCase conv_full_3{"matrix-FULL", "kernel=3x3", 1080, 1920, 3, 3, qlm::ConvMode::FULL};
    inline constexpr ConvCase conv_same_3{"matrix-SAME", "kernel=3x3", 1080, 1920, 3, 3, qlm::ConvMode::SAME};
    inline constexpr ConvCase conv_valid_3{"matrix-VALID", "kernel=3x3", 1080, 1920, 3, 3, qlm::ConvMode::VALID};
    inline constexpr ConvCase conv_full_7{"matrix-FULL", "kernel=7x7", 1080, 1920, 7, 7, qlm::ConvMode::FULL};
    inline constexpr ConvCase conv_same_7{"matrix-SAME", "kernel=7x7", 1080, 1920, 7, 7, qlm::ConvMode::SAME};
    inline constexpr ConvCase conv_valid_7{"matrix-VALID", "kernel=7x7", 1080, 1920, 7, 7, qlm::ConvMode::VALID};
}
