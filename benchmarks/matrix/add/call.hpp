#pragma once

namespace bench
{
    struct AddCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
    };

    inline constexpr AddCase add{"matrix", "", 1080, 1920};
}
