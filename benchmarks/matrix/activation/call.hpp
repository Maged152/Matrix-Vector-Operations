#pragma once

#include "matrix_vector_op.hpp"

namespace bench
{
    struct ActivationCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
        qlm::ActivationMode mode;
    };

    inline constexpr ActivationCase activation_step{"STEP", "", 1080, 1920, qlm::ActivationMode::STEP};
    inline constexpr ActivationCase activation_linear{"LINEAR", "", 1080, 1920, qlm::ActivationMode::LINEAR};
    inline constexpr ActivationCase activation_sigmoid{"SIGMOID", "", 1080, 1920, qlm::ActivationMode::SIGMOID};
    inline constexpr ActivationCase activation_relu{"RELU", "", 1080, 1920, qlm::ActivationMode::RELU};
    inline constexpr ActivationCase activation_tanh{"TANH", "", 1080, 1920, qlm::ActivationMode::TANH};
    inline constexpr ActivationCase activation_leaky_relu{"LEAKY_RELU", "", 1080, 1920, qlm::ActivationMode::LEAKY_RELU};
    inline constexpr ActivationCase activation_swish{"SWISH", "", 1080, 1920, qlm::ActivationMode::SWISH};
    inline constexpr ActivationCase activation_elu{"ELU", "", 1080, 1920, qlm::ActivationMode::ELU};
    inline constexpr ActivationCase activation_gelu{"GELU", "", 1080, 1920, qlm::ActivationMode::GELU};
}
