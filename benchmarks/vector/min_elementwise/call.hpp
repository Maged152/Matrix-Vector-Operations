#pragma once

namespace bench
{
    struct MinElementwiseCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr MinElementwiseCase min_elementwise{"vector", "", 10000000};
}
