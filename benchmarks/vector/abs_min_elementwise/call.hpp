#pragma once

namespace bench
{
    struct AbsMinElementwiseCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr AbsMinElementwiseCase abs_min_elementwise{"vector", "", 10000000};
}
