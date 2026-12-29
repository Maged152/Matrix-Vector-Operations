#pragma once

namespace bench
{
    struct RandomInitCase
    {
        const char* variant;
        const char* param;
        int rows;
        int cols;
        float min_value;
        float max_value;
        unsigned long long seed;
    };

    inline constexpr RandomInitCase random_init{"matrix", "seed=42,range=[-1,1]", 1080, 1920, -1.0f, 1.0f, 42ULL};
}
