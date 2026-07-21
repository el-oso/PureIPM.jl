# PureIPM.jl

A `juliac --trim`-compatible, single-threaded dense convex QP interior-point
solver for bounds-only problems:

```
min  ½ xᵀ Q x + cᵀ x
s.t. l ≤ x ≤ u,   Q ⪰ 0
```

It uses a Mehrotra predictor-corrector primal-dual interior-point method with
Gondzio centrality correctors, built on [PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl)
for the dense linear algebra (Cholesky factorization, matrix-vector products).

**Warm-started solves only.** The solver's time guarantee applies to
warm-started solves that reuse a factorization/basis from a previous solve of
a related problem — cold solves are supported for correctness but carry no
time guarantee.

Part of the "Pure" Julia ecosystem alongside
[PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl),
[PureSparse.jl](https://github.com/el-oso/PureSparse.jl), and
[PureFFT.jl](https://github.com/el-oso/PureFFT.jl).

## Status

Early scaffolding. Not yet functional.
