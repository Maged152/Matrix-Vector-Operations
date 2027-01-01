#pragma once

namespace bench
{
    struct MaxCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr MaxCase max{"matrix", "", 1080, 1920};
}
