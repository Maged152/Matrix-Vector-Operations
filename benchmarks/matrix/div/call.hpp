#pragma once

namespace bench
{
    struct DivCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr DivCase div{"matrix", "", 1080, 1920};
}
