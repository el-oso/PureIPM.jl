# PureIPM.jl — Design Spec (rev 3)

**Date:** 2026-07-21
**Status:** proposed
**Supersedes:** rev 1 and rev 2, both of which were invalidated by measurement on real data.

## 0. What changed and why (read this first)

Revs 1–2 designed around synthetic assumptions. Real customer matrices overturned nearly
all of them. Every item below is a *measured* reversal, not a preference:

| rev 1/2 assumption | measured reality |
|---|---|
| `potrf!` F64 n=800 = 5.76 ms; PureBLAS 1.8× slower than OpenBLAS | **2.40 ms**; PureBLAS is **1.46× FASTER**. Rev 1 omitted `BLAS.set_num_threads(1)`, so OpenBLAS spin threads corrupted it. |
| Float32 factor + F64 refinement is the speed lever | **F32 is dead.** Real cond(Q) ≈ **1e12–6e12** vs F32 ε ≈ 1.2e-7. Validated only on synthetic cond 4–1e6. |
| Freeze the factorization, correct with PCG | **Harmful.** Real warm-restart PCG counts 2–**200** (stalls). Krylov is a poor fit for a dense operator. |
| Warm-starting rescues the budget | **IPMs warm-start poorly.** The interior push resets μ ~9 decades; the barrier must be re-walked. Property, not bug. |
| Repeating structure ⇒ Toeplitz/Kronecker exploit | **All negative.** Toeplitz 0.94, block-Toeplitz 0.53, Kronecker 0.47, displacement rank 118/220. The repetition is a *parameter-layout* periodicity, not matrix-algebra structure. |
| Cost ≈ #factorizations × factor cost | Ignored dozens of accumulated matvecs across ~30 KKT solves. |

**The one lever that survived: `Q` is a Gram matrix `AᵀA` with m < n.** Working from `A`
directly gives both a 4× speedup (Woodbury) and half the condition number.

## 1. Purpose & target

Trim-compatible, single-threaded dense convex QP solver for a **bounds-only** problem
arising from an underdetermined, ill-posed least-squares fit.

```
min  ½‖Ax − b‖² + cᵀx      s.t.  l ≤ x ≤ u
  ⇔  min ½xᵀQx + cᵀx,  Q = AᵀA
```

- **n = 800 fixed** (parameter count, set by the model). **m varies run to run** (available
  measurements). Examples supplied: n = 119–330, m ≈ 220. Production: n = 800.
- Target: 10 ms, 1e-8 relative KKT, old Xeon (Haswell, AVX2), single-threaded, `--trim`.
- **v1 requires finite bounds** (validated at `setup`); infinite bounds deferred.

## 2. Measured anchors

Single-threaded, `BLAS.set_num_threads(1)` — **mandatory before any timing**.

| kernel n=800 | Zen5 | galen (Zen3/AVX2/DDR4 — Haswell proxy) |
|---|---|---|
| `potrf!` F64 | 2.40 ms | **3.60 ms** |
| `symv!` F64 | 24.7 µs | 40.4 µs |
| OpenBLAS `cholesky!` F64 | 3.51 ms | — |

`symv!` beats `gemv!` by 1.45–1.74× on symmetric `Q`, bit-accurate — always use it.

**Real data characteristics** (customer examples): cond(Q) 1.0e12–6.0e12; numerical rank at
1e-8 ≈ 43–54% of n; smooth spectral decay (σ₁ 3.6e7 → σₙ 3.5e-5); density 0.64–0.81.

### 2.1 Cost model — measured, n=800

| m | Woodbury ms/iter (galen) | ×12 iters | ≤10 ms |
|---|---|---|---|
| 100 | 0.24 | 2.8 | ✅ |
| 150 | 0.50 | 6.0 | ✅ |
| **200** | 0.80 | **9.6** | ✅ |
| 250 | 1.34 | 16.1 | ❌ |
| 400 | 3.28 | 39.4 | ❌ |
| dense (any m) | 3.60 | 43.2 | ❌ |

**Budget holds for m ≲ 200 at 12 iterations, m ≲ 240 at 8–9.** Woodbury beats dense up to
m ≈ 420, but beating dense ≠ meeting the deadline.

## 3. Algorithm

Infeasible-start primal-dual interior point, **Float64 throughout**:

- **Mehrotra predictor-corrector**: affine step, `σ = min(1, (μ_aff/μ)³)`, corrector. Both
  solves reuse the iteration's factorization.
- **Gondzio centrality correctors**: optional, default off (measured near-free to drop, and
  they cost extra KKT solves against a tight budget). Increment form if enabled (§4.3).
- **Deadline-aware anytime termination** (§5) — the key robustness property.
- Fraction-to-boundary steps; scaled stopping (§4.4).

Explicitly **not** used, each ruled out by measurement: mixed precision, PCG/Krylov, frozen
factorization, warm-start machinery.

## 4. Linear algebra

Bounds-only ⇒ the Newton system reduces to the SPD `W = Q + Θ`, `Θᵢ = zlᵢ/gᵢ + zuᵢ/tᵢ`,
`g = x−l`, `t = u−x`. Verified derivation (re-derived independently by two reviewers):

```
(Q + Θ) dx = −rd + ctl./g − ctu./t          rd = Qx + c − zl + zu
dg = dx,  dt = −dx
dzl = (ctl − zl∘dg)./g,   dzu = (ctu − zu∘dt)./t
affine:    ctl = −rcl,  ctu = −rcu
corrector: ctl = σμ − rcl − dg_aff∘dzl_aff  (likewise ctu)
```

### 4.1 Two factorization paths, dispatched on m at setup

**The solver takes `A` (m×n), not a pre-formed `Q`.** This is required for the fast path and
halves the condition number (cond A ≈ 1e6 vs cond AᵀA ≈ 1e12).

- **Woodbury path** (m small): `W⁻¹ = Θ⁻¹ − Θ⁻¹Aᵀ(I + AΘ⁻¹Aᵀ)⁻¹AΘ⁻¹`. Factor the **m×m**
  matrix `M = I + AΘ⁻¹Aᵀ` via `syrk!` on column-scaled `A`, then `potrf!`. Cost `m²n + m³/3`.
- **Dense path** (m large): form `Q = AᵀA` once at setup, then `potrf!(Q + Θ)` per iteration.
  Cost `n³/3`.

**Dispatch rule** (evaluated at `setup`, from actual dimensions — no guessing):
`use_woodbury = (m^2*n + m^3/3) < (n^3/3)`, i.e. m ≲ 0.52n.

Because `n` is fixed and `m` varies per run, this self-selects the cheaper path every time.

### 4.2 `potrf!` throws
`PureBLAS.potrf!` raises `PosDefException`; it does not return a flag. Always catch and
return a status. Never let it escape a trimmed entrypoint.

### 4.3 Gondzio correctors (only if enabled)
Increment form: solve `(Q+Θ)δx = (tl−vl)./g − (tu−vu)./t` with **no `−rd` term**, recover
increments from `δx` alone, accumulate, and **revert** if the step length does not improve.

### 4.4 Stopping
`‖rd‖/(1+‖c‖) ≤ tol` **and** `μ/μ₀ ≤ tol`. Absolute tests are meaningless when σ₁ ≈ 3.6e7.
Guard `μ > 0` before `σ`; clamp `σ ≤ 1`.

## 5. Deadline-aware anytime termination

IPM iterates are **strictly inside the bounds by construction**, so an early-terminated
iterate is a feasible, bound-respecting solution — merely less optimal. Therefore:

- `solve!` accepts a **time budget**. It iterates until converged or the budget is spent.
- Status is `OPTIMAL` or `DEADLINE`; the achieved KKT residual is always reported.
- Per-iteration cost is predictable from `(m, n)` via §2.1, so the affordable iteration count
  is estimated at `setup` and the corrector strategy chosen accordingly.
- **Consequence: the deadline is met for every run at every m.** What degrades with large m
  is accuracy, not feasibility.

## 6. Memory & reuse

One preallocated workspace, concrete parametric fields, built with `@kwdef`. Buffers sized
from `(m, n)` at setup. Zero allocation in the hot loop. `Q` (dense path) or the scaled `A`
and `M` (Woodbury path) are preallocated once; only their contents change per iteration.

## 7. API

- `setup(A, b, c, l, u; opts) -> ws` — validates finite bounds, chooses the path, allocates.
  A `Q`-taking constructor exists for callers that cannot supply `A`, restricted to the
  dense path (and documented as numerically inferior).
- `solve!(ws; budget_ms) -> Status` — concrete signature, the `--trim` entrypoint.
- **Instrumentation (§9):** every solve records `n, m, iterations, achieved residual,
  active-bound count, path taken, time breakdown`.

## 8. Trim compatibility

No `__init__` in PureIPM; concrete fields; compile-time path selection where possible (the
m-dispatch happens at `setup`, storing a concrete factorization object). PureBLAS's
`__init__` is **not a blocker** — it survives `--trim` and is guaranteed to execute first;
its only cost is being always embedded. **Verified in phase 0:** real `juliac --trim=safe`
build succeeded, 0 findings from `verify_typeinf_trim`. Open packaging detail: the built
`.so` exported no symbol — a juliac `--output-lib` question to settle in the trim task.

## 9. Instrumentation (design requirement, not a nicety)

Several production unknowns (m distribution, active-set size, achievable accuracy, whether
the deadline binds) cannot be answered before deployment. The solver must therefore emit
per-solve diagnostics so the unknowns answer themselves from production runs, with only
aggregates ever leaving the customer site.

## 10. Quality wiring

StrictMode + TypeContracts as runtime deps (PureBLAS.jl template): `@assert_noalloc`,
`@strict`, `@assert_trim_compatible` on the hot path; `src/contracts.jl` (`@strict_contract`)
**and `src/verify.jl` (`@verify_strict`, included last)**; checks-on `benchmark/audit/` env
with AllocCheck+JET; audit must assert `checks_enabled()`.

**Do not hand-roll `norm`/`dot`** — they allocate 0 bytes, and `sqrt(sum(abs2))` breaks
overflow safety on residuals with 1e16 dynamic range (also a standing PureBLAS rule).

## 11. Testing & benchmarks

- ReTestItems: analytic box QPs/LPs; KKT residual; active-bound correctness; **both paths
  agree** (Woodbury vs dense on the same problem); deadline termination returns a feasible
  bounded iterate; `@inferred setup`.
- Test problems must be **spectrum-controlled** (`U*Diagonal(logspace)*U'`) — `M*M'+nI` has
  cond ≈ 4 and makes conditioning tests vacuous.
- Oracles: HPIPM.jl / OSQP.jl, bench-only, graceful skip, compare objectives.
- **Gate: galen** (Zen3/AVX2/DDR4), clock-locked; `julia -C haswell` is *not* an acceptable
  proxy (changes codegen only, not L3 or bandwidth). Turbo reported separately, never relied
  upon. Gate the **m-sweep** at n=800, not a single point.
- All samples → `bench/results/*.json` with provenance; plots regenerated from JSON only.

## 12. Deferred

Sparse backend; general `Gx≤h` / `Ax=b`; MOI/JuMP; multi-threading (undesirable, in reserve);
infinite bounds; SOCP; GPU; Gondzio on by default.

## 13. Open risks

1. **m distribution in production is unknown** — mitigated by the anytime design (§5) and
   instrumentation (§9) rather than by guessing.
2. **Customer data must never enter VCS.** `examples/` and `*.ser` are gitignored.
3. Whether the pipeline can supply `A` rather than `Q` — determines whether the fast path is
   reachable at all.
4. Explicit Tikhonov regularization is likely worth more than any solver optimization
   (better conditioned, more reproducible, faster) — a modeling recommendation, out of scope
   for v1 but recorded here.
