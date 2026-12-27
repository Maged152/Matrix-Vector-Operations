#pragma once

#include "matrix_vector_op.hpp"

namespace bench
{
    struct ConvCase
    {
        const char* variant;
        const char* param;
        int input_length;
        int kernel_length;
        qlm::ConvMode mode;
    };

    inline constexpr ConvCase conv_full_3{"FULL", "kernel=3", 100000, 3, qlm::ConvMode::FULL};
    inline constexpr ConvCase conv_same_3{"SAME", "kernel=3", 100000, 3, qlm::ConvMode::SAME};
    inline constexpr ConvCase conv_valid_3{"VALID", "kernel=3", 100000, 3, qlm::ConvMode::VALID};
    inline constexpr ConvCase conv_full_13{"FULL", "kernel=13", 100000, 13, qlm::ConvMode::FULL};
    inline constexpr ConvCase conv_same_13{"SAME", "kernel=13", 100000, 13, qlm::ConvMode::SAME};
    inline constexpr ConvCase conv_valid_13{"VALID", "kernel=13", 100000, 13, qlm::ConvMode::VALID};
    inline constexpr ConvCase conv_full_63{"FULL", "kernel=63", 100000, 63, qlm::ConvMode::FULL};
    inline constexpr ConvCase conv_same_63{"SAME", "kernel=63", 100000, 63, qlm::ConvMode::SAME};
    inline constexpr ConvCase conv_valid_63{"VALID", "kernel=63", 100000, 63, qlm::ConvMode::VALID};
    inline constexpr ConvCase conv_full_64{"FULL", "kernel=64", 100000, 64, qlm::ConvMode::FULL};
    inline constexpr ConvCase conv_same_64{"SAME", "kernel=64", 100000, 64, qlm::ConvMode::SAME};
    inline constexpr ConvCase conv_valid_64{"VALID", "kernel=64", 100000, 64, qlm::ConvMode::VALID};
}
