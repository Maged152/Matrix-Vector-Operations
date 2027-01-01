#pragma once

namespace bench
{
    struct MaxElementwiseCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr MaxElementwiseCase max_elementwise{"vector", "", 10000000};
}
