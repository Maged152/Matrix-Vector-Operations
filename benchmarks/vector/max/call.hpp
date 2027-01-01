#pragma once

namespace bench
{
    struct MaxCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr MaxCase max{"vector-reduction", "", 10000000};
}
