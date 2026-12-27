#pragma once

namespace bench
{
    struct DivCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr DivCase div{"vector", "", 10000000};
}
