# MVOp Documentation

MVOp is a CUDA-only C++20 library for **vector and matrix operations**. All computation kernels run on the GPU, while the public API is exposed through small C++ classes (`qlm::Vector`, `qlm::Matrix`, `qlm::Array`) and free functions in the `qlm` namespace.

## Documentation map

```text
docs/
├── README.md                     (this page)
├── build-and-run.md              Build, test, benchmark, and install instructions
├── tests/
│   ├── README.md                 Test suite overview
│   ├── unit-tests.md             GoogleTest unit tests, filters, and coverage
│   └── reference.md              CPU reference implementation used by tests/benchmarks
├── benchmarks/
│   ├── README.md                 Benchmark harness, metrics, and target naming
│   ├── vector.md                 Vector benchmark cases and results format
│   └── matrix.md                 Matrix benchmark cases and results format
└── library/
    ├── README.md                 Library API overview, headers, quick start
    ├── types-and-memory.md       MemType, enums, memory helpers, streams, errors
    ├── vector/
    │   ├── README.md             Vector and Array classes
    │   ├── generic.md            Elementwise, scalar, Sum, and Mean API
    │   ├── dsp.md                Vector Conv (signal convolution)
    │   └── ai.md                 Vector Activation functions
    └── matrix/
        ├── README.md             Matrix class (storage, stride, access)
        ├── generic.md            Matrix Dot (matrix multiplication)
        └── image.md              Matrix Conv (2D image convolution)
```

## Quick links

- [Build and run](build-and-run.md)
- [Library API](library/README.md)
  - [Types and memory model](library/types-and-memory.md)
  - [Vector API](library/vector/README.md)
  - [Matrix API](library/matrix/README.md)
- [Tests](tests/README.md)
- [Benchmarks](benchmarks/README.md)

## Platform note

MVOp requires an NVIDIA CUDA-capable GPU and the CUDA Toolkit. The library target is compiled for CUDA architecture `sm_86` (`CUDA_ARCHITECTURES 86` in `lib/CMakeLists.txt`). Data classes support `CPU`, `GPU`, `UM` (managed), and `PINNED` memory, but GPU operation kernels are currently explicitly instantiated only for `MemType::GPU` and `MemType::UM`.
