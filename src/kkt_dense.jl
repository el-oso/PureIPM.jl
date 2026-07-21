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
