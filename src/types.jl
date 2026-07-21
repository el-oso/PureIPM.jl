"""Bounds-only least-squares QP:  min ½‖Ax−b‖² + cᵀx  s.t. l ≤ x ≤ u."""
struct LSQBox{T <: AbstractFloat}
    m::Int
    n::Int
    A::Matrix{T}
    b::Vector{T}
    c::Vector{T}
    l::Vector{T}
    u::Vector{T}
end

@enum Status OPTIMAL DEADLINE MAXITER STALLED NOTPOSDEF STAGNATED

Base.@kwdef struct Options{T <: AbstractFloat}
    tol::T = T(1.0e-8)
    max_iter::Int = 50
    gondzio_correctors::Int = 3      # max Gondzio centrality correctors per iteration
    tau::T = T(0.995)
    budget_ms::T = T(Inf)            # anytime deadline on the SOLVE phase only; see below
    force_path::Symbol = :auto       # :auto | :woodbury | :dense — :auto uses prefer_woodbury(m,n)
    stall_window::Int = 3            # consecutive non-improving iters before STAGNATED
    lambda::T = zero(T)              # ABSOLUTE Tikhonov weight; see below. DEFAULT OFF.
    lambda_rel::T = zero(T)          # RELATIVE Tikhonov weight, × tr(Q)/n. Unit-invariant.
    smw_tol::T = T(1.0e-8)           # RELATIVE FORWARD ERROR above which :auto drops Woodbury
end

"""
`opts.gondzio_correctors` is the MAXIMUM number of Gondzio centrality correctors attempted
per Newton iteration (`0` disables them). Each one reuses the CURRENT factorization — one
`kkt_solve!`, two `trsv` — and is discarded the moment it stops improving the step length, so
the cost of a wasted corrector is bounded by that solve. Default `3`, measured: n = 800,
m ∈ {100, 200, 400}, cond(A) = 1e6, c = randn(n), box ±1, λ = 0, 3 seeds each — mean over
the 9 problems, iterations 11.6 / 10.0 / 9.3 / 8.4 and wall 32.2 / 28.7 / 27.5 / 25.5 ms for
K = 0 / 1 / 2 / 3, i.e. **−21% wall at K = 3**, monotone in K over the whole sweep. Beyond
the sweep the curve keeps improving weakly and flattens near K ≈ 7 (m = 200: 7 iterations);
`3` is the conservative point of the mandated range rather than a measured optimum.

`opts.lambda` / `opts.lambda_rel` add a Tikhonov term to the PROBLEM, not to the solver:

    min ½‖Ax − b‖² + ½λ‖x‖² + cᵀx    s.t. l ≤ x ≤ u,   λ = lambda + lambda_rel · tr(Q)/n

so the effective Hessian is `Q + λI` and the dual residual is `rd = Qx + λx + c − zl + zu`.
Being a problem term makes the regularization consistent by construction — there is no
inconsistency to thread through the two KKT paths, since `Q + λI + Θ` is just `θ ← θ + λ`.
The effective weight is computed once at `setup` and kept as `ws.lambda_prob`.

**`λ > 0` CHANGES THE PROBLEM BEING SOLVED, and both weights default to zero.** Choosing a
regularization strength on an ill-posed inverse problem is a modelling decision that belongs
to the caller, not to a solver default. Measured on the target class (m = 220, n = 800,
σ(A)² ∈ [1e-12, 1], box ±1e4), the OLD default `lambda = 1e-6` damped 110 of 220 singular
directions: `‖x‖` went 2.61e5 → 2556 (relative bias 0.999) and the misfit `‖Ax−b‖` rose 76%.
It was also not unit-invariant — scaling `A, b` by 100 is the same physical problem, yet the
relative bias moved from 4.5e-1 to 3.3e-4 (box ±1e2), i.e. the amount of regularization
depended on the units the data happened to be measured in.

`lambda_rel` exists for callers who do want a default: it is scaled by `tr(Q)/n`, the mean
eigenvalue of `Q = AᵀA`, which carries the same units as `λ`, so `lambda_rel = 1e-8` means
the same thing regardless of how `A` and `b` are scaled. Prefer it to `lambda` unless the
absolute weight is itself part of the model.

λ is NOT needed for numerical robustness: `_factorize_corrected!` handles a Cholesky
breakdown solver-side (inertia correction on `ws.lambda`) without changing the answer, and
the hybrid path guard (`smw_tol`) handles the Woodbury recovery's loss of accuracy as `θ → 0`.

`opts.budget_ms` is an anytime deadline on the **`solve!` iteration loop only** — its clock
starts at the top of `solve!`, AFTER `setup` has already returned, so it does NOT cover setup
cost. Measured (n = 800, m = 200, cond(A) = 1e6, `BLAS.set_num_threads(1)`): `setup` is
**~0.06 ms** on a hybrid workspace that never forms `Q = AᵀA` (the common case — see the lazy
dense-buffer note on `setup`), but **~2 ms** whenever something forces `Q` to be formed —
`force_path = :dense`, or a hybrid's first mid-solve switch off Woodbury. A caller budgeting
END-TO-END wall time must add setup's cost on top of `budget_ms`.

The deadline is checked at loop top AND again after the affine (predictor) solve each
iteration — not continuously — so a `DEADLINE` return can overshoot `budget_ms`. Worst-case
overshoot is bounded by the cost of one dense factorization plus one Newton solve (the work
between the two checks), more if inertia correction retries (`_factorize_corrected!`, up to
6× on breakdown). The deadline is never interrupted mid-factorization or mid-triangular-solve
— see `solve!`'s docstring for the exact placement.
"""
Options

"""`woodbury` is decided at setup from the ACTUAL (m,n) — n fixed, m varies per run."""
prefer_woodbury(m::Int, n::Int) = (m^2 * n + m^3 ÷ 3) < (n^3 ÷ 3)

Base.@kwdef mutable struct Workspace{T <: AbstractFloat} <: AbstractKKT
    p::LSQBox{T}
    opts::Options{T}
    woodbury::Bool                   # the SETUP decision; fixed. `path_now` is what runs.
    hybrid::Bool                     # both paths' buffers allocated → switching is possible
    path_now::Symbol                 # :woodbury | :dense — the path used by the NEXT solve
    # iterates
    x::Vector{T}; g::Vector{T}; t::Vector{T}; zl::Vector{T}; zu::Vector{T}
    # best-iterate snapshot (see solve!)
    x_best::Vector{T}; zl_best::Vector{T}; zu_best::Vector{T}
    # residuals / targets
    rd::Vector{T}; rcl::Vector{T}; rcu::Vector{T}; ctl::Vector{T}; ctu::Vector{T}
    theta::Vector{T}; rhs::Vector{T}
    # directions
    dx::Vector{T}; dzl::Vector{T}; dzu::Vector{T}; dg::Vector{T}; dt::Vector{T}
    dx_a::Vector{T}; dzl_a::Vector{T}; dzu_a::Vector{T}; dg_a::Vector{T}; dt_a::Vector{T}
    # Gondzio corrector scratch: the increment δ, then the candidate direction+δ, which is
    # committed only if it improves the step length. Never aliases the directions above.
    dx_c::Vector{T}; dzl_c::Vector{T}; dzu_c::Vector{T}; dg_c::Vector{T}; dt_c::Vector{T}
    # dense path
    Q::Matrix{T}; W::Matrix{T}
    # woodbury path
    AS::Matrix{T}; M::Matrix{T}; ym::Vector{T}; tmpn::Vector{T}
    # `smw_fwderr!` scratch: smw_scr holds the solve residual, smw_del the refinement
    # correction. Both must stay distinct from tmpn, which solve_woodbury! clobbers.
    smw_scr::Vector{T}; smw_del::Vector{T}
    # bookkeeping / instrumentation
    iters::Int = 0; factorizations::Int = 0; active_bounds::Int = 0
    resid::T = T(NaN); elapsed_ms::T = zero(T)
    # raw μ and the scale it was judged against, at the RETURNED iterate (see _restore_best!)
    mu_final::T = T(NaN); mu_scale::T = T(NaN)
    status::Status = MAXITER
    best_merit::T = typemax(T); best_iter::Int = 0
    path_switched::Bool = false; switch_iter::Int = -1; smw_resid::T = zero(T)
    # the PROBLEM's Tikhonov weight: opts.lambda + opts.lambda_rel * tr(Q)/n, fixed at setup
    lambda_prob::T
    # working weight: starts at lambda_prob, inflated ×10 per inertia-correction retry
    lambda::T = lambda_prob
end

"""
    setup(A, b, c, l, u; opts=Options{T}())

Build the `Workspace` for `min ½‖Ax−b‖² + cᵀx  s.t. l ≤ x ≤ u`.

Folds `b` into the linear term: `Workspace.p.c` stores `c − Aᵀb`, so the rest of the
solver never needs `b` again (`b` is kept on `LSQBox` only for reference/diagnostics).

The factorization path is chosen from the ACTUAL `(m, n) = size(A)` via `prefer_woodbury`
unless `opts.force_path` overrides it (`:woodbury` or `:dense`).

When `force_path == :auto` picks Woodbury, the workspace is HYBRID: `solve!` can abandon
Woodbury mid-solve once its SMW recovery stops being accurate (see `solve!`). The dense
buffers that switch needs (two n×n matrices, ~10 MB at n = 800, plus the `syrk!` forming
`Q = AᵀA`, ~2.4 ms at m = 200, n = 800) are NOT allocated here — `_ensure_dense!` forms them
at the first switch, so a solve that stays on Woodbury never pays for them. An explicit
`force_path = :woodbury` is honoured literally: no dense buffers ever, and no switch is
possible.
"""
function setup(
        A::Matrix{T}, b::Vector{T}, c::Vector{T}, l::Vector{T}, u::Vector{T};
        opts::Options{T} = Options{T}()
    ) where {T <: AbstractFloat}
    opts.force_path ∈ (:auto, :woodbury, :dense) ||
        throw(ArgumentError("opts.force_path must be :auto, :woodbury, or :dense"))
    m, n = size(A)
    all(isfinite, l) && all(isfinite, u) ||
        throw(ArgumentError("PureIPM v1 requires finite bounds (spec §1)"))
    # Rejected at the trust boundary: a NaN/Inf in the data propagates into x and the
    # residual, and the solver then reports a status with a NaN resid — indistinguishable
    # downstream from a solve that simply never recorded an iterate. O(mn), ~0.02 ms at
    # m = 400, n = 800, i.e. free next to the syrk! below.
    all(isfinite, A) && all(isfinite, b) && all(isfinite, c) ||
        throw(ArgumentError("A, b, c must be finite"))
    all(l .< u) || throw(ArgumentError("require l < u componentwise"))
    wood = opts.force_path == :auto ? prefer_woodbury(m, n) : opts.force_path == :woodbury
    hybrid = wood && opts.force_path == :auto
    v() = Vector{T}(undef, n)
    tmp = v()
    PureBLAS.gemv!(tmp, A, b; trans = 'T')
    c_eff = c .- tmp
    # Eager ONLY when the dense path is certain (`wood == false`). A hybrid gets its Q/W from
    # `_ensure_dense!` at the first switch — see there for why.
    Q = wood ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, n, n)
    wood || PureBLAS.syrk!(Q, A; uplo = 'L', trans = 'T', alpha = one(T), beta = zero(T))
    return Workspace{T}(;
        p = LSQBox{T}(m, n, A, b, c_eff, l, u), opts, woodbury = wood,
        hybrid, path_now = wood ? :woodbury : :dense,
        # tr(Q)/n = ‖A‖_F²/n, the mean eigenvalue of Q — same units as λ, so lambda_rel is
        # unit-invariant. O(mn), and Q is not needed (it may not even be formed).
        lambda_prob = opts.lambda + opts.lambda_rel * sum(abs2, A) / n,
        x = v(), g = v(), t = v(), zl = v(), zu = v(),
        x_best = v(), zl_best = v(), zu_best = v(),
        rd = v(), rcl = v(), rcu = v(), ctl = v(), ctu = v(),
        theta = v(), rhs = v(),
        dx = v(), dzl = v(), dzu = v(), dg = v(), dt = v(),
        dx_a = v(), dzl_a = v(), dzu_a = v(), dg_a = v(), dt_a = v(),
        dx_c = v(), dzl_c = v(), dzu_c = v(), dg_c = v(), dt_c = v(),
        Q = Q,
        W = wood ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, n, n),
        AS = wood ? Matrix{T}(undef, m, n) : Matrix{T}(undef, 0, 0),
        M = wood ? Matrix{T}(undef, m, m) : Matrix{T}(undef, 0, 0),
        ym = Vector{T}(undef, wood ? m : 0), tmpn = v(),
        smw_scr = v(), smw_del = v(),
    )
end

uses_woodbury(ws::Workspace) = ws.woodbury
