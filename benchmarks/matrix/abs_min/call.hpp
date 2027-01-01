#pragma once

namespace bench
{
    struct AbsMinCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr AbsMinCase abs_min{"matrix", "", 1080, 1920};
}
