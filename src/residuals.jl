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
`opts.lambda`, the λ that defines the problem — NOT `ws.lambda`, which may be temporarily
inflated by inertia correction and is a solver-side modification of the Newton matrix only.
"""
function residuals!(ws::Workspace{T}) where {T}
    qmul!(ws.rd, ws, ws.x)
    λ = ws.opts.lambda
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

"""Scaled stopping test: `‖rd‖/(1+‖c‖) ≤ tol` and `μ/μ₀ ≤ tol`."""
function converged(ws::Workspace{T}) where {T}
    gs = ws.mu0 > zero(T) ? ws.mu0 : one(T)
    return norm(ws.rd) / (one(T) + norm(ws.p.c)) <= ws.opts.tol && mu(ws) / gs <= ws.opts.tol
end
