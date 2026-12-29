#pragma once

namespace bench
{
    struct MulCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr MulCase mul{"matrix", "", 1080, 1920};
}
