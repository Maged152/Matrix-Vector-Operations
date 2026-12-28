# Task: simplify the MVOp documentation

Reviewed at commit `b35d3f3`. Nothing was built or run; findings come from reading the code and docs.

## Rules
- Edit documentation only (`README.md`, `docs/`). Do not change code. Code problems are listed at the end for the owner to decide.
- Check every statement against the code before writing it. If the code differs from this file, follow the code and say so.
- Do not commit or push.
- Write for a library user: what it does, how to call it, what can go wrong.
- State each fact once and link to it elsewhere.

## Problem
18 Markdown files, about 1,700 lines, for nine operations (Add, Sub, Mul, Div, Sum, Mean, Conv, Activation, Dot).
- The documentation tree appears twice, and build and test commands appear in several files.
- The "declared but not implemented" list is repeated on several pages.
- API pages describe kernel internals (threads per block, tile size, constant-memory symbol names).
- Test and benchmark pages restate source code (parameter lists, helper functions, executable tables) that will go stale.

## 1. Fix these errors first

| # | Where | Now | Change to |
|---|---|---|---|
| 1 | README, build-and-run | CUDA Toolkit "11+" | 12.0 or newer. `lib/CMakeLists.txt` sets `CUDA_STANDARD 20`, and nvcc supports C++20 from 12.0. |
| 2 | README, build-and-run | CMake 3.18 / 3.22 only | Also say presets need 3.21 (`CMakePresets.json` is version 3). |
| 3 | README | No GPU requirement beyond "CUDA-capable" | Built for `sm_86`: needs compute capability 8.6 or newer. |
| 4 | README | "MIT License (or your chosen license)" | "MIT", linking to `LICENSE`. |
| 5 | build-and-run, Install | "static library ... (DLL under `dll/` on Windows)" | It is a static library. There is no DLL. |
| 6 | build-and-run, Install | Headers from `lib/dependencies` | That folder does not exist. |
| 7 | types-and-memory | `CopyMemory` is synchronous | Not for device-to-device copies: CUDA does not block the host for those. `UM`/`PINNED` copies use `memcpy` and do not wait for stream work. |
| 8 | benchmarks docs | `run_benchmarks.py` is never mentioned | Document it as the main way to run benchmarks (see section 4). |

## 2. Add these missing warnings
Put them in `types-and-memory.md`, and link from the affected function pages.

1. **Synchronize before reading results.** Operations return before the GPU finishes.
2. **`UM` scalars:** vector-scalar operations read the scalar on the host with `val.Get(0)`. If a previous GPU call produced it (for example `Mean`), synchronize first, or a stale value is used. Remove the advice that simply recommends `UM` for speed.
3. **`UM` and `SetMemory`:** for `UM` it fills immediately on the host and ignores the stream. Synchronize first if the stream still uses that buffer.
4. **`Sum` adds to `result`:** set it to zero before every call. `Mean` does this itself.
5. **`Conv` is not safe to run concurrently:** vector and matrix `Conv` share one kernel buffer, limited to 4096 floats.
6. **`RandomInit` is slow:** it copies one element at a time. Use it only for tiny examples.

Also check the "in-place is unsafe" statement. The element-wise and activation kernels read and write the same index, so in-place looks safe for them. Ask the owner whether to support it; until then say "not tested".

## 3. New structure
Follow the style of the `image-processing` repo: a short README, one index of functions, and the same template on every function page.

```text
README.md                  what it is, requirements, quick start, build, link to docs
docs/
  README.md                list of functions and data types with links
  build-and-run.md         build, options, test, benchmark, install
  types-and-memory.md      MemType, enums, streams, warnings, errors
  containers.md            Vector, Array, Matrix
  functions/
    elementwise.md         Add, Sub, Mul, Div (vector and scalar)
    reductions.md          Sum, Mean
    activation.md
    vector-conv.md
    matrix-dot.md
    matrix-conv.md
  development.md           tests, CPU reference, benchmarks, adding a function
```

Move the still-useful content into these files, then delete `docs/library/`, `docs/tests/` and `docs/benchmarks/`. Fix all links afterwards.

Target: README about 60 lines, function pages 40-70 lines each, everything under about 700 lines.

## 4. What goes in each file

### `README.md`
1. One or two sentences: a C++20 CUDA library for float vector and matrix operations.
2. Requirements (with the corrections above).
3. Quick start (below).
4. Build: three commands (configure with preset, build, `ctest`).
5. Link to `docs/README.md`, then license.

Remove the Features bullets, the docs tree, and the long test, benchmark and install sections.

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
Compile and run this before publishing it.

### `docs/README.md`
A bulleted index like `image-processing/doc/README.md`:
- **Vector:** element-wise, reductions, activation, 1D convolution
- **Matrix:** multiplication, 2D convolution
- **Data types:** containers, memory types and enums
- **Planned:** `Cov`, `Corr`, `Dot`, `Angle`, `Mag`, `Unit`, `Var`, `Min`, `Max`, `MinMax`, `Norm`, `ArgMin`, `ArgMax`, `ArgMinMax`, `WeightedSum` (declared, not implemented; calling them fails to link)

The planned list appears only here.

### Function page template
```markdown
# <Name>

One or two sentences, with the formula.
[Implementation](<relative link to the .cu file>)

## API
<signature>

## Parameters
| Name | Description |

## Example
<short, complete, compiles>

## Notes
- Only what a caller needs: required output size, limits, exceptions.
```
Every page states that only `GPU` and `UM` are supported (one line, linking to types-and-memory).

Page-specific notes:
- **elementwise:** length is the shorter input; `dst` is not size-checked.
- **reductions:** zero `result` for `Sum`; results can differ slightly from a CPU sum.
- **activation:** keep the formula table.
- **vector-conv:** kernel is flipped; output length per mode; kernel length <= input length and <= 4096.
- **matrix-dot:** shapes `MxK * KxN = MxN`; no shape checks; needs `#include "matrix/matrix_generic.hpp"`.
- **matrix-conv:** kernel is **not** flipped, unlike vector `Conv` (say this clearly on both pages); output shape per mode; kernel must have no row padding.

Remove threads-per-block, tile size, shared-memory path selection, symbol names and test thresholds.

### `containers.md`
One compact member table per class. Skip copy/move rows and say "copyable and movable" where the code supports it. Explain stride with one small example.

### `build-and-run.md`
Keep: presets, the CMake options table, `ctest` with `-R`, install and `find_package`. Show each command once. State that benchmarks need `MVOp_BUILD_TESTING=ON` because they link `reference`.

Benchmarks section:
```bash
python benchmarks/run_benchmarks.py                 # build, run all, write CSV
python benchmarks/run_benchmarks.py --filter conv   # subset
python benchmarks/run_benchmarks.py --compare A.csv B.csv
```
Check these flags against the script. Results go to `benchmarks/results/bm_result_<timestamp>.csv`. Explain the columns in one short table, and that the CPU baseline is single-threaded and goes through `Get`/`Set`, so speed-ups are higher than against optimized CPU code.

### `development.md`
Short: where tests, reference and benchmarks live, and a checklist for adding a function (header, `.cu`, explicit instantiations, reference, unit test, benchmark, docs page, index entry). No tables of test parameters or executables.

## 5. Code problems found (do not change without approval)
1. `matrix_vector_op.hpp` does not include `matrix/matrix_generic.hpp`, so `Dot` needs a separate include.
2. `lib/CMakeLists.txt` installs `dependencies/`, which does not exist, so `cmake --install` may fail.
3. `MVOp` links `qlm::ThreadPool` publicly, but `MVOpConfig.cmake.in` has no `find_dependency`, so `find_package(MVOp)` may fail. Test install plus a small consumer project before documenting it.
4. `examples/example0.cpp` only prints "Example". The quick start above would be a better example.

## Done when
- Every code example compiles and runs.
- All relative links resolve.
- The eight errors in section 1 are fixed and the warnings in section 2 are present.
- You report what you could not verify.
