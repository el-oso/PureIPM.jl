"""
    qmul!(y, ws, x) -> y

`y .= Q*x`. On the Woodbury path `Q = AᵀA` is never formed: the product is taken as
`Aᵀ(A x)` via two `gemv!` (O(mn), cheaper than O(n²) when m < n/2). On the dense path
`ws.Q` holds `AᵀA` in its lower triangle, so a single `symv!` suffices.
"""
function qmul!(y::Vector{T}, ws::Workspace{T}, x::Vector{T}) where {T}
    if ws.woodbury
        PureBLAS.gemv!(ws.ym, ws.p.A, x)                       # ym = A x    (m)
        PureBLAS.gemv!(y, ws.p.A, ws.ym; trans = 'T')          # y  = Aᵀ ym  (n)
    else
        PureBLAS.symv!(y, ws.Q, x; uplo = 'L')
    end
    return y
end

"""
    residuals!(ws)

Dual residual `rd = Qx + λx + c − zl + zu` (with `ws.p.c` already holding `c − Aᵀb`) and the
complementarity products `rcl = g∘zl`, `rcu = t∘zu`.

The `λx` term is the gradient of the Tikhonov term `½λ‖x‖²` (see `Options`). It uses
`ws.lambda_prob`, the λ that DEFINES the problem — NOT `ws.lambda`, which may be temporarily
inflated by inertia correction and is a solver-side modification of the Newton matrix only.
"""
function residuals!(ws::Workspace{T}) where {T}
    qmul!(ws.rd, ws, ws.x)
    λ = ws.lambda_prob
    @inbounds @simd for i in eachindex(ws.rd)
        ws.rd[i] += λ * ws.x[i] + ws.p.c[i] - ws.zl[i] + ws.zu[i]
        ws.rcl[i] = ws.g[i] * ws.zl[i]
        ws.rcu[i] = ws.t[i] * ws.zu[i]
    end
    return nothing
end

"""Complementarity gap `μ = (Σ rcl + Σ rcu) / 2n`; requires a prior `residuals!`."""
function mu(ws::Workspace{T}) where {T}
    s = zero(T)
    @inbounds @simd for i in eachindex(ws.rcl)
        s += ws.rcl[i] + ws.rcu[i]
    end
    return s / (2 * ws.p.n)
end

"""
    _mu_scale(ws)

Scale the complementarity gap is measured against: `1 + |xᵀc|`, i.e. the magnitude of the
objective's linear term at the current iterate.

NOT `μ₀`. `initialize!` starts at the box midpoint with `zl = zu = 1`, so `μ₀ = (u−l)/2` and
`μ/μ₀` is a function of the BOX WIDTH rather than of the answer: measured on `l = −1e8`,
`u = 1e8`, the solver reported `OPTIMAL` at `resid = 6.7e-10` with a duality gap of 100 — the
reported number was literally `0.0625/1e8`. `1 + |xᵀc|` is a property of the problem and the
iterate, so widening the box no longer buys accuracy the solver did not achieve.
"""
_mu_scale(ws::Workspace{T}) where {T} = one(T) + abs(dot(ws.x, ws.p.c))

"""Scaled stopping test: `‖rd‖/(1+‖c‖) ≤ tol` and `μ ≤ tol·(1+|xᵀc|)` (see `_mu_scale`)."""
function converged(ws::Workspace{T}) where {T}
    return norm(ws.rd) / (one(T) + norm(ws.p.c)) <= ws.opts.tol &&
        mu(ws) <= ws.opts.tol * _mu_scale(ws)
end
