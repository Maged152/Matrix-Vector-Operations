# MVOp

MVOp is a C++20 CUDA library for `float` vector and matrix operations. Kernels run on the GPU, and containers can use CPU, GPU, unified (`UM`), or pinned host memory.

## Requirements

- NVIDIA GPU with compute capability 8.6 or newer (built for `sm_86`)
- CUDA Toolkit 12.0 or newer
- CMake 3.22 or newer (3.18 minimum for the library; presets require 3.21; tests require 3.22)
- C++20 compiler (MSVC, GCC, or Clang with CUDA support)

## Quick Start

```cpp
#include <cstdio>
#include <vector>
#include "matrix_vector_op.hpp"

int main()
{
    const std::vector<float> x{1, 2, 3, 4};
    const std::vector<float> y{10, 20, 30, 40};
    std::vector<float> z(4);

    qlm::Vector<qlm::MemType::GPU> a, b, c(4);
    a.FromCPU(x.data(), 4);
    b.FromCPU(y.data(), 4);

    qlm::Add(a, b, c);
    cudaDeviceSynchronize();

    c.ToCPU(z.data(), 4);
    for (float v : z) std::printf("%g ", v);   // 11 22 33 44
}
```

## Build

`cuda_release` and `cuda_debug` presets build under `build/<preset>`. For single-config generators, omit `--config Release` and `-C Release`.

```bash
cmake --preset cuda_release
cmake --build build/cuda_release --config Release
ctest --test-dir build/cuda_release -C Release --output-on-failure
```

See [docs/build-and-run.md](docs/build-and-run.md) for options, benchmarks, installation, and current install caveats. After installing, the intended CMake usage is:

```cmake
find_package(MVOp CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE qlm::MVOp)
```

## Documentation

See [docs/README.md](docs/README.md) for the operation index, containers, memory model, warnings, and build/development guides.

## License

MIT — see [LICENSE](LICENSE).
