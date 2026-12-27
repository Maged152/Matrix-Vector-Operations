#pragma once

namespace bench
{
    struct SubScalarCase
    {
        const char* variant;
        const char* param;
        int length;
        float scalar_value;
    };

    inline constexpr SubScalarCase sub_scalar{"scalar", "scalar=2", 10000000, 2.0f};
}
