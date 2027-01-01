#pragma once

namespace bench
{
    struct AbsMaxElementwiseCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr AbsMaxElementwiseCase abs_max_elementwise{"vector", "", 10000000};
}
