#pragma once

namespace bench
{
    struct SubCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr SubCase sub{"vector", "", 10000000};
}
