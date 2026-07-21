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

"""Factor the current `(Q + Θ)` system on whichever path `ws` was set up for."""
factorize!(ws::Workspace) = ws.woodbury ? factorize_woodbury!(ws) : factorize_dense!(ws)

"""`x = (Q + Θ)⁻¹ rhs`, using the factorization from the last `factorize!`."""
kkt_solve!(x::Vector{T}, ws::Workspace{T}, rhs::Vector{T}) where {T} =
    ws.woodbury ? solve_woodbury!(x, ws, rhs) : solve_dense!(x, ws, rhs)
