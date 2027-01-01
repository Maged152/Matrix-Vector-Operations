#pragma once

namespace bench
{
    struct MinCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr MinCase min{"vector-reduction", "", 10000000};
}
