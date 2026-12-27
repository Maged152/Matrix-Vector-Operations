#pragma once

namespace bench
{
    struct AddScalarCase
    {
        const char* variant;
        const char* param;
        int length;
        float scalar_value;
    };

    inline constexpr AddScalarCase add_scalar{"scalar", "scalar=2", 10000000, 2.0f};
}
