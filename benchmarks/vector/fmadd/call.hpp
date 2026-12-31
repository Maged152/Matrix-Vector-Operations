#pragma once

namespace bench
{
    struct FMAddCase
    {
        const char* variant;
        const char* param;
        int length;
    };

    inline constexpr FMAddCase fmadd{"vector", "", 10000000};
}
