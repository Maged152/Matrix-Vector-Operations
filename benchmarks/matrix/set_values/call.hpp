#pragma once

namespace bench
{
    struct SetValuesCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
        float value;
    };

    inline constexpr SetValuesCase set_values{"matrix", "value=2", 1080, 1920, 2.0f};
}
