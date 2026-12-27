#pragma once

namespace bench
{
    struct AddCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr AddCase add{"vector", "", 10000000};
}
