#pragma once

namespace bench
{
    struct AbsMinCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr AbsMinCase abs_min{"vector-reduction", "", 10000000};
}
