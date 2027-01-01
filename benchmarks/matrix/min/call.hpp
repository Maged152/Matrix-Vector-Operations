#pragma once

namespace bench
{
    struct MinCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr MinCase min{"matrix", "", 1080, 1920};
}
