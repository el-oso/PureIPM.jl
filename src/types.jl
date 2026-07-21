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
    gondzio_correctors::Int = 0      # default OFF; measured near-free to drop
    tau::T = T(0.995)
    budget_ms::T = T(Inf)            # anytime deadline; Inf = run to convergence
    force_path::Symbol = :auto       # :auto | :woodbury | :dense — :auto uses prefer_woodbury(m,n)
    stall_window::Int = 3            # consecutive non-improving iters before STAGNATED
    lambda::T = T(1.0e-6)            # Tikhonov weight; see below. 0 = unregularized
    smw_tol::T = T(1.0e-9)           # scaled residual above which :auto abandons Woodbury
end

"""
`opts.lambda` adds a Tikhonov term to the PROBLEM, not to the solver:

    min ½‖Ax − b‖² + ½λ‖x‖² + cᵀx    s.t. l ≤ x ≤ u

so the effective Hessian is `Q + λI` and the dual residual is `rd = Qx + λx + c − zl + zu`.
Being a problem term makes the regularization consistent by construction — there is no
inconsistency to thread through the two KKT paths, since `Q + λI + Θ` is just `θ ← θ + λ`.

This is a modelling choice and it changes the answer: for the ill-posed fits this solver
targets (`rank(AᵀA) = m < n`, `cond(Q) ≈ 1e12`) it is the appropriate one — it makes `Q + λI`
positive definite, removes the Cholesky breakdown on the dense path, and removes the
catastrophic cancellation in the Woodbury recovery as `θ → 0`. `lambda = 0` recovers the
exact unregularized problem (and its ~1e-4 accuracy ceiling on that problem class).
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
    qnorm::T                         # ‖Q‖₂ estimate (power iteration at setup); 0 if !hybrid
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
    # dense path
    Q::Matrix{T}; W::Matrix{T}
    # woodbury path
    AS::Matrix{T}; M::Matrix{T}; ym::Vector{T}; tmpn::Vector{T}
    # bookkeeping / instrumentation
    mu0::T = zero(T)
    iters::Int = 0; factorizations::Int = 0; active_bounds::Int = 0
    resid::T = zero(T); elapsed_ms::T = zero(T)
    status::Status = MAXITER
    best_merit::T = typemax(T); best_iter::Int = 0
    path_switched::Bool = false; switch_iter::Int = -1; smw_resid::T = zero(T)
    # working Tikhonov weight: starts at opts.lambda, inflated ×10 per inertia-correction retry
    lambda::T = opts.lambda
end

"""
    setup(A, b, c, l, u; opts=Options{T}())

Build the `Workspace` for `min ½‖Ax−b‖² + cᵀx  s.t. l ≤ x ≤ u`.

Folds `b` into the linear term: `Workspace.p.c` stores `c − Aᵀb`, so the rest of the
solver never needs `b` again (`b` is kept on `LSQBox` only for reference/diagnostics).

The factorization path is chosen from the ACTUAL `(m, n) = size(A)` via `prefer_woodbury`
unless `opts.force_path` overrides it (`:woodbury` or `:dense`).

When `force_path == :auto` picks Woodbury, the workspace is HYBRID: BOTH paths' buffers are
allocated and `Q = AᵀA` is formed here, so `solve!` can abandon Woodbury mid-solve once its
SMW recovery stops being accurate (see `solve!`). That costs two extra n×n matrices (~10 MB
at n = 800) and one `syrk!`. An explicit `force_path = :woodbury` is honoured literally —
only the Woodbury buffers are allocated and no switch is possible.

`ws.qnorm` is a `‖Q‖₂` estimate used as the scale in the SMW residual test. It is computed
by 20 power iterations on `v ← Aᵀ(Av)` (i.e. `σmax(A)²`) rather than by a cheap bound such as
`n·max(diag Q)`: that bound overestimates by up to a factor `n`, which would deflate the
scaled residual and make the switch fire too late. Only computed when hybrid.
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
    all(l .< u) || throw(ArgumentError("require l < u componentwise"))
    wood = opts.force_path == :auto ? prefer_woodbury(m, n) : opts.force_path == :woodbury
    hybrid = wood && opts.force_path == :auto
    v() = Vector{T}(undef, n)
    tmp = v()
    PureBLAS.gemv!(tmp, A, b; trans = 'T')
    c_eff = c .- tmp
    dense_bufs = !wood || hybrid
    Q = dense_bufs ? Matrix{T}(undef, n, n) : Matrix{T}(undef, 0, 0)
    dense_bufs && PureBLAS.syrk!(Q, A; uplo = 'L', trans = 'T', alpha = one(T), beta = zero(T))
    return Workspace{T}(;
        p = LSQBox{T}(m, n, A, b, c_eff, l, u), opts, woodbury = wood,
        hybrid, path_now = wood ? :woodbury : :dense,
        qnorm = hybrid ? _qnorm_est(A) : zero(T),
        x = v(), g = v(), t = v(), zl = v(), zu = v(),
        x_best = v(), zl_best = v(), zu_best = v(),
        rd = v(), rcl = v(), rcu = v(), ctl = v(), ctu = v(),
        theta = v(), rhs = v(),
        dx = v(), dzl = v(), dzu = v(), dg = v(), dt = v(),
        dx_a = v(), dzl_a = v(), dzu_a = v(), dg_a = v(), dt_a = v(),
        Q = Q,
        W = dense_bufs ? Matrix{T}(undef, n, n) : Matrix{T}(undef, 0, 0),
        AS = wood ? Matrix{T}(undef, m, n) : Matrix{T}(undef, 0, 0),
        M = wood ? Matrix{T}(undef, m, m) : Matrix{T}(undef, 0, 0),
        ym = Vector{T}(undef, wood ? m : 0), tmpn = v(),
    )
end

uses_woodbury(ws::Workspace) = ws.woodbury

"""`σmax(A)² ≈ ‖AᵀA‖₂` by 20 power iterations on `v ← Aᵀ(Av)`. Setup-only, O(20mn)."""
function _qnorm_est(A::Matrix{T}) where {T}
    m, n = size(A)
    v = fill(one(T) / sqrt(T(n)), n)
    w = Vector{T}(undef, m)
    λ = zero(T)
    for _ in 1:20
        PureBLAS.gemv!(w, A, v)
        PureBLAS.gemv!(v, A, w; trans = 'T')
        λ = norm(v)
        λ > zero(T) || return zero(T)
        v ./= λ
    end
    return λ
end
