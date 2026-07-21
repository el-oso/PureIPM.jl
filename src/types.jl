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
end

"""`woodbury` is decided at setup from the ACTUAL (m,n) — n fixed, m varies per run."""
prefer_woodbury(m::Int, n::Int) = (m^2 * n + m^3 ÷ 3) < (n^3 ÷ 3)

Base.@kwdef mutable struct Workspace{T <: AbstractFloat}
    p::LSQBox{T}
    opts::Options{T}
    woodbury::Bool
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
end

"""
    setup(A, b, c, l, u; opts=Options{T}())

Build the `Workspace` for `min ½‖Ax−b‖² + cᵀx  s.t. l ≤ x ≤ u`.

Folds `b` into the linear term: `Workspace.p.c` stores `c − Aᵀb`, so the rest of the
solver never needs `b` again (`b` is kept on `LSQBox` only for reference/diagnostics).

The factorization path is chosen from the ACTUAL `(m, n) = size(A)` via `prefer_woodbury`
unless `opts.force_path` overrides it (`:woodbury` or `:dense`); only the chosen path's
buffers are allocated. On the dense path, `Q = AᵀA` is formed once, here.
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
    v() = Vector{T}(undef, n)
    tmp = v()
    PureBLAS.gemv!(tmp, A, b; trans = 'T')
    c_eff = c .- tmp
    Q = wood ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, n, n)
    wood || PureBLAS.syrk!(Q, A; uplo = 'L', trans = 'T', alpha = one(T), beta = zero(T))
    return Workspace{T}(;
        p = LSQBox{T}(m, n, A, b, c_eff, l, u), opts, woodbury = wood,
        x = v(), g = v(), t = v(), zl = v(), zu = v(),
        x_best = v(), zl_best = v(), zu_best = v(),
        rd = v(), rcl = v(), rcu = v(), ctl = v(), ctu = v(),
        theta = v(), rhs = v(),
        dx = v(), dzl = v(), dzu = v(), dg = v(), dt = v(),
        dx_a = v(), dzl_a = v(), dzu_a = v(), dg_a = v(), dt_a = v(),
        Q = Q,
        W = wood ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, n, n),
        AS = wood ? Matrix{T}(undef, m, n) : Matrix{T}(undef, 0, 0),
        M = wood ? Matrix{T}(undef, m, m) : Matrix{T}(undef, 0, 0),
        ym = Vector{T}(undef, wood ? m : 0), tmpn = v(),
    )
end

uses_woodbury(ws::Workspace) = ws.woodbury
