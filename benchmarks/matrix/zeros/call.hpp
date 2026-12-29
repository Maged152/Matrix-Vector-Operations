#pragma once

namespace bench
{
    struct ZerosCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr ZerosCase zeros{"matrix", "", 1080, 1920};
}
