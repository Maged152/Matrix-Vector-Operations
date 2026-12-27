#pragma once

namespace bench
{
    struct MulScalarCase
    {
        const char* variant;
        const char* param;
        int length;
        float scalar_value;
    };

    inline constexpr MulScalarCase mul_scalar{"scalar", "scalar=2", 10000000, 2.0f};
}
