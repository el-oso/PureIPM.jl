"""
θᵢ = zlᵢ/gᵢ + zuᵢ/tᵢ + λ — the primal-dual barrier diagonal added to `Q`.

The `+λ` (`ws.lambda`, the working Tikhonov weight) is how `Q + λI` enters BOTH KKT paths:
the Newton matrix is `Q + λI + Θ`, i.e. exactly `θ ← θ + λ`, so neither path needs to know
about the regularization. It also keeps θ bounded away from 0, which is what makes the
Woodbury recovery numerically usable.
"""
function assemble_theta!(ws::Workspace{T}) where {T}
    λ = ws.lambda
    @inbounds @simd for i in eachindex(ws.theta)
        ws.theta[i] = ws.zl[i] / ws.g[i] + ws.zu[i] / ws.t[i] + λ
    end
    return ws.theta
end

"""
    _ensure_dense!(ws)

Allocate the dense path's `Q`/`W` and form `Q = AᵀA`, unless that has already happened.

A HYBRID workspace (`force_path = :auto` that chose Woodbury) may never use the dense path
at all, and paying for it at `setup` costs two n×n matrices (~10 MB at n = 800) plus a
`syrk!` (~2.4 ms at m = 200, n = 800) on every solve that stays on Woodbury. So the hybrid
allocates nothing dense at setup and calls this from the ONE place that can need it — the
accuracy-guard switch in `_kkt_solve_checked!`. `force_path = :dense` stays eager: there the
dense path is certain, and deferring would only move the same cost into the first iteration.

This is the one allocation `solve!` can make, and only on the single iteration where a hybrid
abandons Woodbury — the same lazily-grown-then-cached class as PureBLAS's `trsm!` scratch. The
zero-allocation guarantee is stated on a warmed workspace, which this leaves intact: after the
switch `size(ws.Q, 1) == n` and every later call returns immediately.

`qmul!` keys off `ws.woodbury` — the SETUP decision, not `path_now` — so it takes the
`Aᵀ(Ax)` route on a hybrid workspace even after the switch, and never reads a `Q` that may
not exist. That is load-bearing for laziness, not just a flop-count preference.
"""
function _ensure_dense!(ws::Workspace{T}) where {T}
    n = ws.p.n
    size(ws.Q, 1) == n && return nothing
    ws.Q = Matrix{T}(undef, n, n)
    ws.W = Matrix{T}(undef, n, n)
    PureBLAS.syrk!(ws.Q, ws.p.A; uplo = 'L', trans = 'T', alpha = one(T), beta = zero(T))
    return nothing
end

"""`W = chol(Q + Θ)` (lower). Returns `false` on a Cholesky breakdown."""
function factorize_dense!(ws::Workspace{T}) where {T}
    n = ws.p.n
    copyto!(ws.W, ws.Q)
    @inbounds for i in 1:n
        ws.W[i, i] += ws.theta[i]
    end
    ok = try
        PureBLAS.potrf!(ws.W; uplo = 'L')
        true
    catch e
        e isa PosDefException || rethrow()
        false
    end
    ok && (ws.factorizations += 1)
    return ok
end

"""`x = (Q + Θ)⁻¹ r` via the stored Cholesky factor."""
function solve_dense!(x::Vector{T}, ws::Workspace{T}, r::Vector{T}) where {T}
    copyto!(x, r)
    PureBLAS.trsv!(ws.W, x; uplo = 'L', trans = 'N')
    PureBLAS.trsv!(ws.W, x; uplo = 'L', trans = 'T')
    return x
end
