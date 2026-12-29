#pragma once

namespace bench
{
    struct ZerosCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr ZerosCase zeros{"vector", "", 10000000};
}
