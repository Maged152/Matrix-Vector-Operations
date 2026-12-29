#pragma once

namespace bench
{
    struct RandomInitCase
    {
        const char* variant;
        const char* param;
        int length;
        float min_value;
        float max_value;
        unsigned long long seed;
    };

    inline constexpr RandomInitCase random_init{"vector", "seed=42,range=[-1,1]", 10000000, -1.0f, 1.0f, 42ULL};
}
