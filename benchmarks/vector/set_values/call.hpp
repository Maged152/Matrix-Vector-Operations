#pragma once

namespace bench
{
    struct SetValuesCase
    {
        const char* variant;
        const char* param;
        int length;
        float value;
    };

    inline constexpr SetValuesCase set_values{"vector", "value=2", 10000000, 2.0f};
}
