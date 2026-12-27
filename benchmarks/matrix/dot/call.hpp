#pragma once

namespace bench
{
    struct DotCase
    {
        const char* variant;
        const char* param;
        int size;
    };

    inline constexpr DotCase dot{"matrix", "", 2048};
}
