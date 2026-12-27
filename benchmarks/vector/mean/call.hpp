#pragma once

namespace bench
{
    struct MeanCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr MeanCase mean{"vector", "", 10000000};
}
