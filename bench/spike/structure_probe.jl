# Characterize the repeating structure of a Hessian Q.
#
# Usage:
#   jl -e 'include("bench/spike/structure_probe.jl"); probe("/path/to/Q.csv")'
#   jl -e 'include("bench/spike/structure_probe.jl"); probe("/path/to/Q.bin"; n=800)'
#   jl -e 'include("bench/spike/structure_probe.jl"); probe(Q)'    # an in-memory Matrix
#
# Accepts: .csv (delimited), .bin (raw Float64, column-major, pass n), or a Matrix directly.
#
# Answers, ordered by how much each would buy us:
#   1. Toeplitz / block-Toeplitz  -> generalized Schur factorization, O(n^2 b) not O(n^3)
#   2. Low displacement rank      -> superfast Toeplitz-like solvers
#   3. Kronecker (A kron B)       -> factor the small factors instead
#   4. Hierarchical low rank      -> HODLR/HSS solvers, O(n log^2 n)
#   5. Global low rank            -> Woodbury / low-rank update
#   6. Bandedness                 -> banded Cholesky, O(n b^2)
using LinearAlgebra, Printf, Statistics

divisors_upto_half(n) = [b for b in 1:n if iszero(n % b) && b <= n ÷ 2]

# ---------------------------------------------------------------- loading
function load_matrix(path::AbstractString; n::Union{Nothing, Int} = nothing)
    lower = lowercase(path)
    if endswith(lower, ".bin")
        isnothing(n) && error("pass n=... for a raw .bin (Float64, column-major)")
        raw = read(path)
        length(raw) == n * n * 8 || error("size mismatch: $(length(raw)) bytes vs n=$n")
        return Matrix(reshape(reinterpret(Float64, raw), n, n))
    elseif endswith(lower, ".csv") || endswith(lower, ".txt") || endswith(lower, ".dat")
        rows = [parse.(Float64, split(strip(l), r"[,\s;]+")) for l in eachline(path) if !isempty(strip(l))]
        return Matrix(reduce(hcat, rows)')
    end
    return error("unrecognized extension: $path (use .csv/.txt/.dat/.bin, or pass a Matrix)")
end

relerr(A, B) = norm(A .- B) / max(norm(A), eps())
numrank(A; tol = 1.0e-8) = (s = svdvals(A); count(>(tol * max(s[1], eps())), s))

# ---------------------------------------------------------------- 1. Toeplitz
"""Best Toeplitz approximation: average each diagonal. rel-err 0 => exactly Toeplitz."""
function toeplitz_score(Q)
    n = size(Q, 1)
    d = Dict{Int, Vector{Float64}}()
    @inbounds for j in 1:n, i in 1:n
        push!(get!(d, i - j, Float64[]), Q[i, j])
    end
    m = Dict(k => mean(v) for (k, v) in d)
    T = [m[i - j] for i in 1:n, j in 1:n]
    return relerr(Q, T), T
end

# ---------------------------------------------------------------- 2. block-Toeplitz
"""For each block size b | n, average over block-diagonals and report the rel-err."""
function block_toeplitz_scores(Q)
    n = size(Q, 1)
    out = Tuple{Int, Float64}[]
    for b in divisors_upto_half(n)
        nb = n ÷ b
        acc = Dict{Int, Matrix{Float64}}()
        cnt = Dict{Int, Int}()
        for J in 1:nb, I in 1:nb
            k = I - J
            blk = @view Q[((I - 1) * b + 1):(I * b), ((J - 1) * b + 1):(J * b)]
            if haskey(acc, k)
                acc[k] .+= blk
                cnt[k] += 1
            else
                acc[k] = Matrix(blk)
                cnt[k] = 1
            end
        end
        for k in keys(acc)
            acc[k] ./= cnt[k]
        end
        T = similar(Q)
        for J in 1:nb, I in 1:nb
            T[((I - 1) * b + 1):(I * b), ((J - 1) * b + 1):(J * b)] .= acc[I - J]
        end
        push!(out, (b, relerr(Q, T)))
    end
    return out
end

# ---------------------------------------------------------------- 3. displacement rank
"""rank(Q - Z Q Z') with Z the down-shift. Low => Toeplitz-like => superfast solvers."""
function displacement_rank(Q; tol = 1.0e-8)
    n = size(Q, 1)
    Z = diagm(-1 => ones(n - 1))
    return numrank(Q .- Z * Q * Z'; tol)
end

# ---------------------------------------------------------------- 4. Kronecker
"""Van Loan-Pitsianis: nearest A (b1 x b1) kron B (b2 x b2). Low residual => Kronecker."""
function kronecker_scores(Q)
    n = size(Q, 1)
    out = Tuple{Int, Int, Float64, Int}[]
    for b1 in divisors_upto_half(n)
        b1 < 2 && continue
        b2 = n ÷ b1
        R = Matrix{Float64}(undef, b1 * b1, b2 * b2)
        @inbounds for j1 in 1:b1, i1 in 1:b1
            blk = @view Q[((i1 - 1) * b2 + 1):(i1 * b2), ((j1 - 1) * b2 + 1):(j1 * b2)]
            R[(j1 - 1) * b1 + i1, :] = vec(blk)
        end
        s = svdvals(R)
        res = length(s) > 1 ? sqrt(max(sum(abs2, @view s[2:end]), 0)) / max(s[1], eps()) : 0.0
        push!(out, (b1, b2, res, count(>(1.0e-8 * s[1]), s)))
    end
    return out
end

# ---------------------------------------------------------------- 5. hierarchical low rank
"""Numerical rank of off-diagonal blocks at several split levels (HODLR-ness)."""
function hodlr_scores(Q; tol = 1.0e-8)
    n = size(Q, 1)
    out = Tuple{Int, Int, Int}[]
    for lvl in 1:3
        k = n ÷ (2^lvl)
        k < 8 && break
        push!(out, (lvl, k, numrank(Matrix(@view Q[1:k, (k + 1):2k]); tol)))
    end
    return out
end

# ---------------------------------------------------------------- 6. banding
"""Fraction of Frobenius energy inside bandwidth w."""
function band_energy(Q)
    n = size(Q, 1)
    tot = sum(abs2, Q)
    out = Tuple{Int, Float64}[]
    for w in (1, 2, 4, 8, 16, 32, 64, 128, 256)
        w >= n && continue
        e = 0.0
        @inbounds for j in 1:n, i in 1:n
            abs(i - j) <= w && (e += abs2(Q[i, j]))
        end
        push!(out, (w, e / tot))
    end
    return out
end

# ---------------------------------------------------------------- driver
probe(path::AbstractString; n = nothing) = probe(load_matrix(path; n))

function probe(Q::AbstractMatrix)
    Q = Matrix{Float64}(Q)
    n = size(Q, 1)
    @printf("\n=== Q: %d x %d ===\n", n, size(Q, 2))
    sym = relerr(Q, Q')
    @printf("symmetry rel-err      : %.3e %s\n", sym, sym < 1.0e-12 ? "(symmetric)" : "(NOT symmetric)")
    @printf("density (nonzero frac): %.4f\n", count(!iszero, Q) / length(Q))
    @printf("distinct values       : %d of %d entries\n", length(unique(Q)), length(Q))
    ev = eigvals(Symmetric(Q))
    @printf(
        "eigenvalues           : min %.3e  max %.3e  cond %.3e\n",
        minimum(ev), maximum(ev), maximum(ev) / max(abs(minimum(ev)), eps())
    )
    @printf("global numerical rank : %d / %d\n", numrank(Q), n)

    te, _ = toeplitz_score(Q)
    @printf(
        "\n[1] Toeplitz rel-err  : %.3e %s\n", te,
        te < 1.0e-10 ? "<-- EXACTLY Toeplitz" : te < 1.0e-2 ? "<-- nearly Toeplitz" : ""
    )

    println("\n[2] block-Toeplitz (best 8 block sizes):")
    bt = sort(block_toeplitz_scores(Q); by = x -> x[2])
    for (b, e) in bt[1:min(8, end)]
        @printf("    b=%-5d rel-err %.3e %s\n", b, e, e < 1.0e-10 ? "<-- EXACT" : e < 1.0e-2 ? "<-- near" : "")
    end

    dr = displacement_rank(Q)
    @printf(
        "\n[3] displacement rank : %d / %d %s\n", dr, n,
        dr <= 20 ? "<-- LOW: Toeplitz-like, superfast solvers apply" : ""
    )

    println("\n[4] Kronecker (best 5):")
    kr = sort(kronecker_scores(Q); by = x -> x[3])
    for (b1, b2, res, rk) in kr[1:min(5, end)]
        @printf(
            "    %-4d x %-4d residual %.3e (kron-rank %d) %s\n", b1, b2, res, rk,
            res < 1.0e-10 ? "<-- EXACT Kronecker" : res < 1.0e-2 ? "<-- near" : ""
        )
    end

    println("\n[5] off-diagonal numerical rank (HODLR-ness):")
    for (lvl, k, r) in hodlr_scores(Q)
        @printf("    level %d block %dx%d rank %d %s\n", lvl, k, k, r, r <= k ÷ 8 ? "<-- LOW: hierarchical solvers apply" : "")
    end

    println("\n[6] banded energy:")
    for (w, f) in band_energy(Q)
        @printf("    |i-j|<=%-5d %.6f\n", w, f)
    end
    println()
    return nothing
end
