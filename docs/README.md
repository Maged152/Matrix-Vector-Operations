# MVOp Documentation

- **Vector operations**
  - [Element-wise](functions/elementwise.md): `Add`, `Sub`, `Mul`, `Div` (vector-vector and vector-scalar), `Min`, `Max`, `AbsMin`, `AbsMax` (vector-vector), `FMAdd` (vector-vector-vector)
  - [Reductions](functions/reductions.md): `Sum`, `Mean`, `Dot`, `Norm`, `Min`, `Max`, `AbsMin`, `AbsMax`
  - [Activation](functions/activation.md): `Activation`
  - [1D convolution](functions/vector-conv.md): `Conv`
- **Matrix operations**
  - [Element-wise](functions/matrix-elementwise.md): `Add`, `Sub`, `Mul`, `Div` (matrix-matrix and matrix-scalar), `Min`, `Max`, `AbsMin`, `AbsMax` (matrix-matrix)
  - [Activation](functions/activation.md): `Activation`
  - [Multiplication](functions/matrix-dot.md): `Dot`
  - [2D convolution](functions/matrix-conv.md): `Conv`
- **Data types**
  - [Containers](containers.md): `Vector`, `Array`, `Matrix`
  - [Types and memory](types-and-memory.md): `MemType`, enums, streams, warnings, errors, memory helpers
- **Build and development**
  - [Build and run](build-and-run.md)
  - [Development](development.md)

## Planned operations

These vector functions are declared in `vector/vector_generic.hpp` or `vector/vector_reduction.hpp` but not implemented in `lib/source`; calling them fails to link:

`Corr`, `Angle`, `Mag`, `Unit`, `Var`, `MinMax`, `ArgMin`, `ArgMax`, `ArgMinMax`, `WeightedSum`.
