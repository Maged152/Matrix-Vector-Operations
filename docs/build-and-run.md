# Build and Run

Requirements are listed in the [README](../README.md).

## Configure and build

Presets are `cuda_release` and `cuda_debug`; both build under `build/<preset>`. The commands below assume a multi-config generator; for a single-config generator, omit `--config Release` and `-C Release`.

```bash
cmake --list-presets
cmake --preset cuda_release
cmake --build build/cuda_release --config Release
```

Without a preset, configure with `cmake -S . -B build` and build with `cmake --build build`. Presets require CMake 3.21 or newer.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `BUILD_TESTING` | `ON` | From `include(CTest)`; gates test registration together with `MVOp_BUILD_TESTING`. |
| `MVOp_BUILD_TESTING` | `ON` | Builds `tests/` (CPU reference library and GoogleTest unit tests). |
| `MVOp_BUILD_EXAMPLES` | `ON` | Builds `examples/`. |
| `MVOp_BUILD_BENCHMARKS` | `ON` | Builds `benchmarks/`. |

Benchmarks link the `reference` target from `tests/reference`; keep `MVOp_BUILD_TESTING=ON` when `MVOp_BUILD_BENCHMARKS=ON`.

## Tests

Tests are registered with `gtest_discover_tests()`. Use `ctest -N` to list test names if you want to filter them.

```bash
ctest --test-dir build/cuda_release -C Release --output-on-failure
ctest --test-dir build/cuda_release -C Release -N
ctest --test-dir build/cuda_release -C Release -R VectorAdd
ctest --test-dir build/cuda_release -C Release -R VectorAdd -V
```

Tests live in `tests/unit_tests`; the CPU reference implementation is in `tests/reference`. See [Development](development.md).

## Benchmarks

Run the Python driver from the repository root:

```bash
python benchmarks/run_benchmarks.py
python benchmarks/run_benchmarks.py --filter conv
python benchmarks/run_benchmarks.py --compare A.csv B.csv
```

The script configures and builds the `benchmarks` target with preset `cuda_release` (configuration `Release`), discovers `bench_*` executables under the build directory, runs each one, and writes a CSV to `benchmarks/results/bm_result_<timestamp>.csv`. Use `--no-build` to skip configure/build, `--preset` or `--build-dir` to change the build, `--output` to choose the CSV path, `--timeout` for a per-executable timeout (seconds), and `--filter NAME` (comma-separated or repeated) to select executables by case-insensitive substring of the executable name. `--compare` matches rows by `operation`, `variant`, `size`, and `param`; differing values are written as `A|B`, and `--compare-output`, `--rtol`, and `--atol` control output and numeric tolerance.

CSV columns:

| Column | Meaning |
| --- | --- |
| `operation`, `variant`, `size`, `param` | Benchmark identity from the result header. |
| `cpu_ms`, `gpu_ms`, `speedup` | Reference time, GPU time, and `cpu_ms / gpu_ms`. |
| `snr_db`, `max_error` | SNR for vector/matrix output checks; absolute error for scalar reductions. The other column is empty. |
| `status` | `PASS` or `FAIL` (the script exits nonzero on failures, timeouts, or parse errors). |
| `gpu_name`, `date`, `git_commit` | Run metadata collected from `nvidia-smi`, the local clock, and git. |

The CPU baseline is single-threaded and reads/writes elements through `Get`/`Set`, so reported speedups are higher than against optimized CPU code. Each executable warms up the GPU once before timing one call plus stream synchronization.

## Install and CMake package

The install rules place the static library in `lib/`, public headers from `lib/include` in `include/`, and CMake package files (`MVOpConfig.cmake`, `MVOpConfigVersion.cmake`, `MVOpTargets.cmake`) in `cmake/`. The build-tree target alias is `qlm::MVOp`.

```bash
cmake --install build/cuda_release --config Release --prefix ./install
```

Intended usage after installation:

```cmake
find_package(MVOp CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE qlm::MVOp)
```

Point `CMAKE_PREFIX_PATH` at the install prefix if it is not in a standard search path.

> Known issues (verified): `lib/CMakeLists.txt` lists a missing `lib/dependencies/` directory when installing headers; the install command still succeeds, but nothing is installed from that path. `MVOpConfig.cmake` does not call `find_dependency` for `qlm::ThreadPool`, so `find_package(MVOp CONFIG REQUIRED)` fails with "missing `qlm::ThreadPool`" unless the ThreadPool package is found first. The installed export also defines `qlmMVOp` (the namespace is `qlm`, without `::`), not `qlm::MVOp`. A working consumer configuration today is:
>
> ```cmake
> find_package(ThreadPool CONFIG REQUIRED)
> find_package(MVOp CONFIG REQUIRED)
> target_link_libraries(my_app PRIVATE qlmMVOp)
> ```
