#pragma once

namespace bench
{
    struct MulCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr MulCase mul{"vector", "", 10000000};
}
