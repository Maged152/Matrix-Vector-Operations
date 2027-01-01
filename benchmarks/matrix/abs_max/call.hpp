#pragma once

namespace bench
{
    struct AbsMaxCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr AbsMaxCase abs_max{"matrix", "", 1080, 1920};
}
