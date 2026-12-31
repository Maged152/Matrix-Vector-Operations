#pragma once

namespace bench
{
    struct DotCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr DotCase dot{"vector", "", 10000000};
}
