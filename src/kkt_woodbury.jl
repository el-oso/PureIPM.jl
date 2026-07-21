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
Scaled residual of the last solve, `‖W x − rhs‖ / (‖W‖_est ‖x‖ + eps)` with `W = Q + Θ`.
`‖W‖_est = ws.qnorm + max θ`. Costs one `qmul!` (~40 µs at n = 800). Clobbers `ws.tmpn`
(and `ws.ym` on the Woodbury path), neither of which is live after a `kkt_solve!`.
"""
function smw_residual(ws::Workspace{T}, x::Vector{T}, rhs::Vector{T}) where {T}
    qmul!(ws.tmpn, ws, x)
    s = zero(T)
    @inbounds @simd for i in eachindex(x)
        r = ws.tmpn[i] + ws.theta[i] * x[i] - rhs[i]
        s += r * r
    end
    wnorm = ws.qnorm + maximum(ws.theta)
    return sqrt(s) / (wnorm * norm(x) + eps(T))
end
