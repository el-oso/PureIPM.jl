# PureIPM.jl

A `juliac --trim`-compatible, single-threaded, dense `Float64` interior-point solver, part of
the **Pure Julia Ecosystem** (siblings: [PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl),
[PureSparse.jl](https://github.com/el-oso/PureSparse.jl),
[PureFFT.jl](https://github.com/el-oso/PureFFT.jl)), built on PureBLAS for the dense linear
algebra. It solves the bounds-only convex QP

```
min  ½‖Ax − b‖² + ½λ‖x‖² + cᵀx
s.t. l ≤ x ≤ u
```

## The distinguishing design choice

PureIPM takes **`A`, not a pre-formed Hessian `Q = AᵀA`**. Forming the Gram matrix squares the
condition number (`cond(A) = 1e6` → `cond(Q) = 1e12`) and destroys `A`'s low-rank structure.
Because PureIPM never has to form `Q` unless a factorization path chooses to, it converges on
rank-deficient, ill-conditioned problems that a solver taking a pre-formed Hessian cannot.

## How it works

Mehrotra predictor-corrector with Gondzio multiple centrality correctors (default 3, measured
−20.8% wall time on the target problem class). Two factorization paths are dispatched on `m`:
Woodbury (`m×m` system) when `m²n + m³/3 < n³/3`, dense Cholesky (`n×n` system) otherwise. On a
hybrid workspace, an **accuracy-aware mid-solve switch** measures the Woodbury solve's forward
error via one refinement step and defects permanently to the dense path once it degrades.
Inertia correction handles Cholesky breakdown; best-iterate tracking with stagnation detection
returns the best point found rather than wherever a diverging iteration stopped; the deadline
(`budget_ms`) is an anytime, best-effort bound on the solve phase, checked twice per iteration.

## Honest performance and limitations

Measured on galen (Zen3/AVX2/DDR4, clock-locked), `n = 800`, `cond(A) = 1e6`, unless noted.

- **HPIPM is ~2× faster per iteration** on problems it can solve (4.5–4.6 ms/iter vs our
  ~9–11 ms). PureIPM is not the faster solver.
- Our advantage is structural, not speed: taking `A` means never forming a singular Hessian,
  and stagnation detection stops early on genuinely hard problems. At `cond(A) = 1e12`, full
  rank: PureIPM returns in 43 ms; HPIPM grinds through 50 iterations / 230 ms to the same
  objective. Neither converges to tolerance — PureIPM just recognizes it sooner.
- **Warm starting is correct but never faster — do not use it for speed.** It is a supported
  option, not a recommended path. Measured (n = 800, m = 200, cond(A) = 1e6, structure fixed,
  values perturbed; iterations warm vs cold): 12/9, 12/10, 13/9, 16/11, 13/10 at perturbation
  1e-4, 1e-3, 1e-2, 5e-2, 2e-1 — OPTIMAL every time, converging to the cold answer, but
  costing MORE iterations and more wall time at every perturbation. The `delta`/`mu_target`
  sweep behind those defaults has no interior optimum: iterations fall monotonically as the
  re-centring push grows, and its limit *is* the cold start. See `set_warmstart!`'s docstring
  and `bench/warm_loop.jl`.
  (Earlier versions did not converge at all — `set_warmstart!` kept the previous problem's
  multipliers, which put the seed at μ ≈ 0 with a huge dual residual, and every solve hit
  MAXITER with an answer 65% away from the cold one.)
- `λ` (Tikhonov weight) defaults to **0** — it changes the problem being solved, not just its
  conditioning. On an ill-posed fit, `λ > 0` can move the answer by ~89%. Use `lambda_rel` for
  a unit-invariant choice if a default is wanted.
- `budget_ms` bounds only the `solve!` iteration loop, not `setup` — see its docstring for
  measured setup cost and the worst-case deadline overshoot.

## Quick start

```julia
using PureIPM, LinearAlgebra

n = 5
A = Matrix(sqrt(2.0) * I, n, n)                  # any m×n matrix, rank-deficient is fine
b = zeros(n)
c = fill(-2.0, n)
l = fill(-10.0, n)
u = fill(0.5, n)

ws = setup(A, b, c, l, u)                        # opts = Options{Float64}(...) to override defaults
status = solve!(ws)                              # OPTIMAL, DEADLINE, MAXITER, STALLED, NOTPOSDEF, STAGNATED
ws.x                                              # the (possibly best-effort) solution
diagnostics(ws)                                   # iters, resid, elapsed_ms, path taken, ...
```

## Status

Functional: 247 passing tests (2 broken by design, on a path documented as unreachable at its
current tolerance). Single-threaded, `Float64` only, bounds-only constraints — see the source
docstrings (`Options`, `setup`, `solve!`) for the full set of guarantees and their measured
costs.
