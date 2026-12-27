#pragma once

namespace bench
{
    struct DivScalarCase
    {
        const char* variant;
        const char* param;
        int length;
        float scalar_value;
    };

    inline constexpr DivScalarCase div_scalar{"scalar", "scalar=2", 10000000, 2.0f};
}
