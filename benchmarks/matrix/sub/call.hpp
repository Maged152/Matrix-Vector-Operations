#pragma once

namespace bench
{
    struct SubCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr SubCase sub{"matrix", "", 1080, 1920};
}
