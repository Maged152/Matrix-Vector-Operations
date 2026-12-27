#pragma once

namespace bench
{
    struct SumCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr SumCase sum{"vector", "", 10000000};
}
