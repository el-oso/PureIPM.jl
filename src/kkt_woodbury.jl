"""
    factorize_woodbury!(ws) -> Bool

`M = I + A Θ⁻¹ Aᵀ` (m×m), formed by column-scaling `A` by `sqrt(1/θ)` into `ws.AS`, then
`syrk!`, then `potrf!`. Returns `false` on a Cholesky breakdown.
"""
function factorize_woodbury!(ws::Workspace{T}) where {T}
    A, m, n = ws.p.A, ws.p.m, ws.p.n
    @inbounds for j in 1:n
        s = sqrt(one(T) / ws.theta[j])
        @simd for i in 1:m
            ws.AS[i, j] = A[i, j] * s
        end
    end
    PureBLAS.syrk!(ws.M, ws.AS; uplo = 'L', trans = 'N', alpha = one(T), beta = zero(T))
    @inbounds for i in 1:m
        ws.M[i, i] += one(T)
    end
    ok = try
        PureBLAS.potrf!(ws.M; uplo = 'L')
        true
    catch e
        e isa PosDefException || rethrow()
        false
    end
    ok && (ws.factorizations += 1)
    return ok
end

"""`x = Θ⁻¹r − Θ⁻¹Aᵀ M⁻¹ A Θ⁻¹ r`  (Sherman–Morrison–Woodbury for `(Θ + AᵀA)⁻¹ r`)."""
function solve_woodbury!(x::Vector{T}, ws::Workspace{T}, r::Vector{T}) where {T}
    @inbounds @simd for i in eachindex(x)
        ws.tmpn[i] = r[i] / ws.theta[i]
    end
    PureBLAS.gemv!(ws.ym, ws.p.A, ws.tmpn)
    PureBLAS.trsv!(ws.M, ws.ym; uplo = 'L', trans = 'N')
    PureBLAS.trsv!(ws.M, ws.ym; uplo = 'L', trans = 'T')
    PureBLAS.gemv!(x, ws.p.A, ws.ym; trans = 'T')
    @inbounds @simd for i in eachindex(x)
        x[i] = ws.tmpn[i] - x[i] / ws.theta[i]
    end
    return x
end

"""Factor the current `(Q + Θ)` system on the path `ws` is CURRENTLY running (`ws.path_now`)."""
factorize!(ws::Workspace) =
    ws.path_now === :woodbury ? factorize_woodbury!(ws) : factorize_dense!(ws)

"""`x = (Q + Θ)⁻¹ rhs`, using the factorization from the last `factorize!`."""
kkt_solve!(x::Vector{T}, ws::Workspace{T}, rhs::Vector{T}) where {T} =
    ws.path_now === :woodbury ? solve_woodbury!(x, ws, rhs) : solve_dense!(x, ws, rhs)

"""
    smw_fwderr!(δ, ws, x, rhs, scratch) -> T

Relative forward-error estimate of the last Woodbury solve: `‖δ‖/‖x‖`, where `δ` solves
`W δ = rhs − W x` with `W = Q + Θ` — i.e. ONE step of iterative refinement.

This replaces the old norm-scaled residual `‖Wx − rhs‖/(‖W‖‖x‖)`. That test divided by the
LARGEST eigenvalue of `W`, while the forward error is bounded by `resid·cond(W)`; in the IPM
endgame `min θ → 0` pushes `cond(W)` to ~1e17, so the scaled residual understated the actual
error in `dx` by many orders of magnitude and accepted directions with 3 correct digits
(measured: scaled residual 4.7e-10 — passing a 1e-9 tolerance — at a true relative forward
error of 3.6e-4). One refinement step is a genuine relative forward-error estimate and costs
~0.03 ms at n = 800.

`δ` is returned in the caller's buffer so an ACCEPTED solve can apply it for free (measured
to improve `dx` by 100–500×). `scratch` must NOT alias `ws.tmpn` (clobbered by
`solve_woodbury!`), `ws.ym`, `x`, or `rhs`.
"""
function smw_fwderr!(
        δ::Vector{T}, ws::Workspace{T}, x::Vector{T}, rhs::Vector{T}, scratch::Vector{T}
    ) where {T}
    qmul!(scratch, ws, x)
    @inbounds @simd for i in eachindex(x)
        scratch[i] = rhs[i] - scratch[i] - ws.theta[i] * x[i]
    end
    solve_woodbury!(δ, ws, scratch)
    return norm(δ) / (norm(x) + eps(T))
end
