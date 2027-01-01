#pragma once

namespace bench
{
    struct AbsMaxCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr AbsMaxCase abs_max{"vector-reduction", "", 10000000};
}
