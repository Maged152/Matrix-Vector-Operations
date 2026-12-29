#pragma once

namespace bench
{
    struct MulScalarCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
        float scalar_value;
    };

    inline constexpr MulScalarCase mul_scalar{"matrix-scalar", "scalar=2", 1080, 1920, 2.0f};
}
