# PureIPM.jl — Design Spec

**Date:** 2026-07-21 (rev 2 — after adversarial review + corrected measurements)
**Status:** proposed (awaiting review)

## 1. Purpose & hard target

A **trim-compatible, single-threaded dense convex QP solver** using a primal-dual interior
point method, in the `Pure*` family (reuses PureBLAS dense Cholesky).

**Governing hard spec** (an existing deployed system):

- Solve `min ½xᵀQx + cᵀx s.t. l ≤ x ≤ u` (bounds-only), `Q` **800×800, ~80% dense**.
- **Under 10 ms** per solve, to **1e-8** KKT accuracy.
- Target: **old Xeon, Haswell µarch, AVX2 only**, multi-core. *(Exact model TBD from user —
  needed to pin L3 size and clock; see §12.1.)*
- **Single-threaded.** Threading is possible but undesirable; fallback only, with sign-off.
- **`juliac --trim` compatible** solve path.

> **SCOPE DECISION (rev 2):** the 10 ms budget applies to **warm-started solves only**.
> Cold solves are supported for correctness but carry **no time guarantee**. This is forced
> by measurement, not preference — see §3.

## 2. Problem form

```
min  ½ xᵀ Q x + cᵀ x
s.t. l ≤ x ≤ u          (bounds only)
     Q ⪰ 0
```

LP is the `Q = 0` case. **v1 requires finite `l` and `u`** — infinite bounds are validated
and rejected at `setup` (see §11); supporting them needs per-variable masking of the
zl/zu/Θ/μ terms, deferred.

## 3. Measured anchors (rev 2 — supersedes rev 1, which was wrong)

All single-threaded, n=800, `BLAS.set_num_threads(1)`.

> **rev 1 was contaminated.** The original benchmark omitted `BLAS.set_num_threads(1)`, so
> OpenBLAS's idle **spin-wait threads** contended with the single-threaded PureBLAS
> measurement. It reported potrf! F64 = 5.76 ms and "PureBLAS 1.8× slower than OpenBLAS."
> Both were wrong. Corrected below. **Always pin BLAS threads before any comparison.**

| kernel | Zen5 (DDR5, AVX-512) | **galen** (Zen3, AVX2, DDR4) |
|---|---|---|
| `potrf!` F64 | 2.396 ms (71 GFLOP/s) | 3.662 ms (47 GFLOP/s) |
| `potrf!` F32 | 1.195 ms (143 GFLOP/s) | **1.953 ms** (87 GFLOP/s) |
| `symv!` F64 | 24.7 µs (207 GB/s) | **40.4 µs** (126 GB/s) |
| `gemv!` F64 | 41.6 µs | 58.8 µs |
| `trsv!` F32 N / T | 15.2 / 22.2 µs | 29.8 / 34.4 µs |
| **1 PCG iteration** (symv+2 trsv) | 62.1 µs | **104.6 µs** |
| OpenBLAS `cholesky!` F64 | 3.507 ms | — |

**PureBLAS `potrf!` is 1.46× FASTER than OpenBLAS**, consistent with PureBLAS's own
non-negotiable ≥1.0× gate.

**`symv!` beats `gemv!` by 1.45–1.74×** on the symmetric `Q` and is bit-accurate
(rel err 1.5e-15). The matvec **must** use `symv!(...; uplo='L')`.

**Cache residency:** `symv!` holds ~126 GB/s (galen) / ~213 GB/s (Zen5) flat out to
n≈1600 (20 MB). Our working set is `Q` (5.12 MB F64) + `L32` (2.56 MB F32) ≈ **7.7 MB —
L3-resident on both**. DRAM generation (DDR4 vs DDR5) is therefore **not** the binding
factor at this size; L3 bandwidth is.

### 3.1 Cost model and why cold is out

Per iteration the dominant costs are one `potrf!` (if refactoring) and, per KKT solve,
`n_pcg` PCG iterations. Mehrotra does 2 KKT solves/iteration plus Gondzio correctors.

| scenario | Zen5 | galen (AVX2/DDR4) | verdict |
|---|---|---|---|
| cold, refactor every iteration (15 it) | ~22 ms | ~36 ms | ✗ |
| cold, frozen factor (30 PCG its/solve) | ~57 ms | ~97 ms | ✗ |
| **warm 3 it, reuse factor across solves** | ~2.3 ms | **~3.9 ms** | ✓ |
| warm 3 it + 1 refactor | ~3.4 ms | ~5.8 ms | ✓ |

Real Haswell is ~1.5–2.5× slower than galen → warm-start lands **~6–15 ms**. Margin is
thin; the levers are fewer PCG iterations (μ-scaled inexact tolerance, §5) and never
refactoring mid-solve.

## 4. Algorithm

Infeasible-start primal-dual interior point:

- **Mehrotra predictor-corrector**: affine step, `σ = (μ_aff/μ)³` (clamped to ≤1), corrector.
  Both solves reuse the same factorization.
- **Gondzio multiple centrality correctors** (default on, capped): extra solves against the
  same factor. **Each corrector solves an INCREMENT system** — see §5.3, this is where rev 1
  was wrong.
- **Warm-start is the primary and only time-guaranteed path.** The factorization
  **persists across solves**: a warm solve reuses the previous solve's factor and normally
  performs **zero** factorizations. This is the mechanism that makes 10 ms reachable.
- **Adaptive refactor** only when PCG degrades past a threshold, or on `potrf!` failure.
- Fraction-to-boundary step lengths; scaled relative stopping (§5.4).

## 5. Linear algebra

Bounds-only ⇒ the Newton system reduces to the SPD

```
W_k = Q + Θ_k ,    Θᵢ = zlᵢ/gᵢ + zuᵢ/tᵢ ,   g = x−l, t = u−x
```

Verified derivation (independently re-derived by both reviewers, no sign errors):

```
(Q + Θ) dx = −rd + rcl_t/g − rcu_t/t
rd  = Qx + c − zl + zu
dg = dx,  dt = −dx
dzl = (rcl_t − zl∘dg)/g,   dzu = (rcu_t − zu∘dt)/t
```

### 5.1 Kernels
- **Matvec: `symv!(y, Q, v; uplo='L')`** then `y .+= Θ.*v`. Never `gemv!` (1.45–1.74× slower).
- **Factor: `potrf!(L32; uplo='L')` in Float32.**
- **Backsolve: two `trsv!` (N then T)**, Float32.

### 5.2 Mixed precision — this part works
F32 factor + **F64 PCG** on the true `W`. Measured: at κ(W)=5.8e7 the F32-preconditioned
F64 PCG converges in **2 iterations to 1e-12**.

> **rev 1's analysis was wrong.** It claimed convergence "at rate ~κ·u_F32 ~ 10 → stall."
> That heuristic is not the operative mechanism: the ill-conditioning is **diagonal** (Θ),
> so under Jacobi scaling the effective condition number is modest, and the F32 Cholesky is
> backward-stable, so F64 PCG recovers the digits. **Mixed precision is the safe part of
> this design.** The real risk is *factor staleness* and the *raw budget* (§12).

**Equilibration:** Jacobi-scale `W` (or Ruiz-equilibrate `Q` once at setup) before the F32
factor — this is the theoretical basis for the above and is cheap.

### 5.3 Gondzio corrector — increment form (rev 1 was wrong 3 ways)
A corrector solves an **increment** system:
```
(Q+Θ) δx = (tl − vl)/g − (tu − vu)/t        # NO −rd term
δzl = (rcl_t − zl∘δx)/g                      # recovered from δx, not total dx
dx += δx; dzl += δzl; ...                    # accumulate
```
and the direction is **reverted** if the corrector does not improve the step length.

### 5.4 Inexact PCG and stopping
- PCG tolerance is **μ-scaled** (`η_k ~ min(0.1, μ)`), not a fixed 1e-10 — inexact-IPM
  theory permits it and it cuts total matvecs several-fold (directly buys budget).
- **Hard PCG iteration cap derived from the time budget** (~10), refactor on hit.
- Stopping: `‖rd‖/(1+‖c‖) ≤ tol` **and** μ scaled by its initial value (not absolute).
- Guard `μ > 0` before `σ = (μ_aff/μ)³`; clamp `σ ≤ 1`.

## 6. Memory & factorization reuse

- One preallocated workspace, **concrete parametric fields**; construct with `@kwdef`
  (a 34-slot positional constructor edited by hand is a silent-transposition trap).
- **The factor persists across `solve!` calls** — this is the core mechanism, not an
  optimization.
- Zero allocation in the hot loop (StrictMode `@assert_noalloc`). Verified: PureBLAS
  `potrf!`/`symv!`/`trsv!` are allocation-clean at n=800 (0 net bytes).

## 7. API

- `PureIPMWorkspace{Tf,Tr}` — `Tf`=Float32 (factor), `Tr`=Float64 (residual/refine).
- `setup(qp; opts) -> ws` — allocates once, validates bounds finite.
- `solve!(ws; warmstart=false) -> Status` — concrete signature = the `--trim` entrypoint.
- `AbstractKKT` TypeContracts contract documents `factorize!`/`solve!` for future backends.
  **Not a runtime dispatch point** — one concrete type, selected at compile time.

## 8. Trim compatibility

- No `__init__` in PureIPM; concrete fields; no runtime dynamic dispatch or `Dict` selection.
- `@enum`, `mutable struct`, `Base.@ccallable` all verified trim-safe by review.
- **Known dependency risk: PureBLAS *has* an `__init__`** (`src/lbt.jl`). PureBLAS ships a
  `juliac/build.jl` so this likely works, but it must be **smoke-tested in phase 0**, not
  discovered at the end.
- `potrf!` **throws `PosDefException`** — must be caught, never allowed to escape a trimmed
  entrypoint.
- MOI is **not** trim-compatible → separate non-trim wrapper, off the entrypoint. Deferred.

## 9. Quality wiring

- Runtime deps: `PureBLAS`, `StrictMode`, `TypeContracts`, `LinearAlgebra`.
- `@assert_noalloc` / `@strict` / `@assert_trim_compatible` on the hot path.
- `src/contracts.jl` (`@strict_contract`) **and `src/verify.jl` (`@verify_strict`, included
  last)** — rev 1 listed `verify.jl` but no task created it, so contracts were never enforced.
- Checks-on `benchmark/audit/` env with `AllocCheck`+`JET`; audit must assert
  `checks_enabled()` (a vacuous audit is not a pass).
- **Do not hand-roll `norm`/`dot`.** They allocate 0 bytes, and a naive `sqrt(sum(abs2))`
  violates PureBLAS's standing overflow-safety rule on residuals with 1e16 dynamic range.

## 10. Testing, benchmarks & documentation

### 10.1 Correctness (ReTestItems)
- Analytic box QPs/LPs; KKT residual; active-bound correctness; frozen vs exact agreement.
- **Test problems must be spectrum-controlled** (`U*Diagonal(logspace)*U'`). `Q = M*M'+nI`
  has **cond ≈ 4** — it is not ill-conditioned and makes endgame tests vacuous.
- `@inferred setup(qp)` — `fieldtype` on a concrete type proves nothing about inference.
- Cross-check vs **HPIPM.jl and OSQP.jl** (registered, bench/test-only, graceful skip).
  Compare objective values (ADMM rarely hits 1e-10); require `status == :Solved`.
- No-alloc test on the hot loop; `TrimCheck` on the entrypoint.

### 10.2 Performance gate
- **Warm-start scenario is the gate.** n=800, ~80% dense, 1e-8, single-threaded.
- **Gate host: galen** (Zen3, **AVX2-only, DDR4**) — a genuine ISA+memory proxy for Haswell.
  `julia -C haswell` is **not** an acceptable proxy: it changes codegen only, not L3 or
  bandwidth (measured effect just 1.26× vs a real ~5× gap).
- Clock-locked via `bench/fleet_freqlock.sh lock`; a run that fails `verify` is discarded.
- **Turbo is allowed but never relied upon**: gate = locked-clock median; turbo reported
  separately as bonus.

**The target machine is not accessible — ever.** galen is the only gate, so the Haswell
derate is an explicit, documented assumption rather than something we can verify:

| | galen (Zen3) | Haswell Xeon (est.) | ratio |
|---|---|---|---|
| sustained clock | ~3.6 GHz | ~2.4 GHz | 1.5× |
| FP/AVX2 IPC | Zen3 | Haswell (lower) | ~1.2× |
| **L3 bandwidth** (dominates: PCG is bandwidth-bound) | 126 GB/s | ~40–60 GB/s | **2–3×** |
| **blended derate** | — | — | **1.5–2.5×** |

**GATE: warm-start median ≤ 4 ms on clock-locked galen** — which yields ≤10 ms on Haswell
at the 2.5× worst-case derate. Revise this threshold once the Xeon **part number** arrives
(it pins L3 size and base clock, hence the true derate). If the part has small L3
(<8 MB) the 7.7 MB working set spills to DDR4 and the derate is worse than 2.5× —
re-run the §3 cache sweep reasoning at that point.

### 10.3 Reproducible methodology
- Every sample → `bench/results/*.json` with host/clock/ISA/Julia provenance.
- Plots regenerated **from saved JSON only**.
- `BLAS.set_num_threads(1)` before *any* comparison (the rev-1 lesson).
- Oracles run when installable, skip gracefully otherwise.

### 10.4 Documentation
- **DocumenterVitepress**, deployed via **`DocumenterVitepress.deploydocs`**.
- Pages: algorithm, API, **trim build**, benchmarks (methodology + locked-vs-turbo).
- **Coveralls** coverage badge.

## 11. Deferred (interface preserved, not built)

Sparse `SparseKKT`; general `Gx≤h` / `Ax=b`; dense augmented `sytrf!` (20.9 ms/factor —
measured, far too slow); MOI/JuMP wrapper; multi-threading; **infinite bounds**; SOCP; GPU.

## 12. Open risks — verify by measurement

1. **Xeon model unknown, and the target is permanently inaccessible.** We can never measure
   on it, so the 1.5–2.5× derate in §10.2 is an assumption, not a measurement. The **part
   number** (user to supply) pins L3 size and base clock and lets us tighten it. Until then
   the galen gate is **≤4 ms**. Risk: if L3 <8 MB the working set spills to DDR4 and the
   derate exceeds 2.5×.
2. **PRIMARY — warm-start budget on real Haswell.** Phase-0 must model a *full warm solve*,
   not one Newton solve (rev 1's go/no-go rule was off by ~30×).
3. **Factor staleness across solves.** Measured PCG iterations with a frozen factor:
   matched Θ → 2; frozen μ=1e-6 applied at 1e-8 → 6; frozen μ=1e-2 applied at 1e-8 → **30**.
   Warm-start keeps Θ close, so 2–6 is the expected regime — **this must be validated on
   real perturbed-problem sequences**, not synthetic Θ jumps.
4. PureBLAS `__init__` trim-safety — smoke-test in phase 0.
5. `potrf!` F32 breakdown on a PSD-but-singular `Q` — needs regularization + catch.
