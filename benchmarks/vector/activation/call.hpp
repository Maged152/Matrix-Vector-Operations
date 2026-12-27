#pragma once

#include "matrix_vector_op.hpp"

namespace bench
{
    struct ActivationCase
    {
        const char* variant;
        const char* param;
        int length;
        qlm::ActivationMode mode;
    };

    inline constexpr ActivationCase activation_step{"STEP", "", 10000000, qlm::ActivationMode::STEP};
    inline constexpr ActivationCase activation_linear{"LINEAR", "", 10000000, qlm::ActivationMode::LINEAR};
    inline constexpr ActivationCase activation_sigmoid{"SIGMOID", "", 10000000, qlm::ActivationMode::SIGMOID};
    inline constexpr ActivationCase activation_relu{"RELU", "", 10000000, qlm::ActivationMode::RELU};
    inline constexpr ActivationCase activation_tanh{"TANH", "", 10000000, qlm::ActivationMode::TANH};
    inline constexpr ActivationCase activation_leaky_relu{"LEAKY_RELU", "", 10000000, qlm::ActivationMode::LEAKY_RELU};
    inline constexpr ActivationCase activation_swish{"SWISH", "", 10000000, qlm::ActivationMode::SWISH};
    inline constexpr ActivationCase activation_elu{"ELU", "", 10000000, qlm::ActivationMode::ELU};
    inline constexpr ActivationCase activation_gelu{"GELU", "", 10000000, qlm::ActivationMode::GELU};
}
