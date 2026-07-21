using PureBLAS, LinearAlgebra, BenchmarkTools, Printf, Random, Dates

BLAS.set_num_threads(1)   # MANDATORY — OpenBLAS spin threads corrupt timings

"""SPD Q with a CONTROLLED condition number (M*M'+nI gives cond≈4 — useless)."""
function make_Q(n::Int, condQ::Float64, seed::Int)
    Random.seed!(seed)
    F = qr(randn(n, n))
    U = Matrix(F.Q)
    λ = exp10.(range(0, log10(condQ); length = n))
    return Symmetric(U * Diagonal(λ) * U') |> Matrix
end

"""Θ on the central path at barrier μ: active bounds ~1/μ, inactive ~μ."""
function theta_at(n::Int, mu::Float64, seed::Int)
    Random.seed!(seed + 1)
    act = rand(n) .< 0.3
    return [act[i] ? 1 / mu : mu for i in 1:n]
end

function build_f32!(L32, Q, Θ)
    n = size(Q, 1)
    @inbounds for j in 1:n
        for i in 1:n
            L32[i, j] = Float32(Q[i, j])
        end
        L32[j, j] += Float32(Θ[j])
    end
    try
        PureBLAS.potrf!(L32; uplo = 'L')
        return true
    catch e
        e isa PosDefException || rethrow()
        return false           # potrf! THROWS; never assume success
    end
end

wmul!(y, Q, Θ, v) = (
    PureBLAS.symv!(y, Q, v; uplo = 'L');   # symv, NOT gemv
    @inbounds @simd for i in eachindex(y)
        y[i] += Θ[i] * v[i]
    end; y
)

function precond!(z, L32, w32, r)
    @inbounds @simd for i in eachindex(w32)
        w32[i] = Float32(r[i])
    end
    PureBLAS.trsv!(L32, w32; uplo = 'L', trans = 'N')
    PureBLAS.trsv!(L32, w32; uplo = 'L', trans = 'T')
    @inbounds @simd for i in eachindex(z)
        z[i] = Float64(w32[i])
    end
    return z
end

function pcg!(x, Q, Θ, b, L32, w32, r, z, p, Ap; tol = 1.0e-10, maxit = 200)
    fill!(x, 0.0)
    copyto!(r, b)
    precond!(z, L32, w32, r)
    copyto!(p, z)
    rz = dot(r, z)
    bn = norm(b)
    it = 0
    for k in 1:maxit
        it = k
        wmul!(Ap, Q, Θ, p)
        pAp = dot(p, Ap)
        pAp > 0 || break                      # breakdown guard
        α = rz / pAp
        @inbounds @simd for i in eachindex(x)
            x[i] += α * p[i]
            r[i] -= α * Ap[i]
        end
        norm(r) / bn <= tol && break
        precond!(z, L32, w32, r)
        rzn = dot(r, z)
        β = rzn / rz
        rz = rzn
        @inbounds @simd for i in eachindex(p)
            p[i] = z[i] + β * p[i]
        end
    end
    return it
end

const SCENARIOS = (
    ("matched (refactor)", 1.0e-8, 1.0e-8),
    ("warm drift 1 decade", 1.0e-7, 1.0e-8),
    ("warm drift 2 decades", 1.0e-6, 1.0e-8),
    ("cold freeze mid-path", 1.0e-2, 1.0e-8),
)

function staleness_study(; n = 800, condQ = 1.0e6)
    Q = make_Q(n, condQ, 42)
    L32 = Matrix{Float32}(undef, n, n)
    w32 = Vector{Float32}(undef, n)
    x = zeros(n)
    b = randn(n)
    r, z, p, Ap = similar(x), similar(x), similar(x), similar(x)
    @printf("cond(Q)=%.1e\n%-28s %8s %12s\n", condQ, "scenario", "pcg_its", "rel_res")
    rows = NamedTuple{(:label, :mu_factor, :mu_actual, :pcg_its, :rel_res, :ok), Tuple{String, Float64, Float64, Int, Float64, Bool}}[]
    for (label, mu_f, mu_a) in SCENARIOS
        Θf, Θa = theta_at(n, mu_f, 7), theta_at(n, mu_a, 7)
        if !build_f32!(L32, Q, Θf)
            println("  potrf FAILED for $label")
            push!(rows, (; label, mu_factor = mu_f, mu_actual = mu_a, pcg_its = -1, rel_res = NaN, ok = false))
            continue
        end
        its = pcg!(x, Q, Θa, b, L32, w32, r, z, p, Ap)
        wmul!(Ap, Q, Θa, x)
        res = norm(Ap .- b) / norm(b)
        @printf("%-28s %8d %12.2e\n", label, its, res)
        push!(rows, (; label, mu_factor = mu_f, mu_actual = mu_a, pcg_its = its, rel_res = res, ok = true))
    end
    return rows
end

function warm_solve_estimate(;
        n = 800, condQ = 1.0e6, ipm_iters = 3,
        kkt_per_iter = 2, gondzio = 2, pcg_its = 6
    )
    Q = make_Q(n, condQ, 42)
    Θ = theta_at(n, 1.0e-8, 7)
    L32 = Matrix{Float32}(undef, n, n)
    w32 = Vector{Float32}(undef, n)
    x = randn(n)
    y = zeros(n)
    bf = @benchmark build_f32!($L32, $Q, $Θ) samples = 20 evals = 1
    t_fact = median(bf).time / 1.0e6
    t_symv = (@belapsed PureBLAS.symv!($y, $Q, $x; uplo = 'L')) * 1.0e3
    t_pre = (@belapsed precond!($y, $L32, $w32, $x)) * 1.0e3
    t_pcg_it = t_symv + t_pre
    solves = ipm_iters * (kkt_per_iter + gondzio)
    t_warm = solves * pcg_its * t_pcg_it + ipm_iters * t_symv     # ZERO factorizations
    @printf("\nhost=%s  n=%d cond(Q)=%.0e\n", gethostname(), n, condQ)
    @printf("F32 factor      %7.3f ms   (warm solves do ZERO of these)\n", t_fact)
    @printf("  symv! (F64)   %7.3f ms\n", t_symv)
    @printf("  precond (F32) %7.3f ms\n", t_pre)
    @printf("1 PCG iteration %7.3f ms\n", t_pcg_it)
    @printf("WARM solve est  %7.3f ms   (%d solves x %d pcg its)\n", t_warm, solves, pcg_its)
    @printf("  + 1 refactor  %7.3f ms\n", t_warm + t_fact)
    @printf("GATE (galen <= 4 ms): %s\n", t_warm <= 4.0 ? "GO" : "NO-GO")
    return (; n, condQ, ipm_iters, kkt_per_iter, gondzio, pcg_its, solves, t_fact, t_symv, t_pre, t_pcg_it, t_warm)
end

# --- minimal JSON writer (ponytail: 20 lines beats adding a dep for one file) ---
jsonval(x::AbstractString) = '"' * replace(x, '\\' => "\\\\", '"' => "\\\"") * '"'
jsonval(x::Bool) = x ? "true" : "false"
jsonval(x::Integer) = string(x)
jsonval(x::AbstractFloat) = isfinite(x) ? string(x) : "null"
jsonval(x::NamedTuple) = "{" * join((jsonval(string(k)) * ":" * jsonval(v) for (k, v) in pairs(x)), ",") * "}"
jsonval(x::AbstractVector) = "[" * join(jsonval.(x), ",") * "]"

function run_all(outpath::AbstractString; n = 800)
    stale = Pair{String, Any}[]
    for condQ in (1.0e4, 1.0e6)
        rows = staleness_study(; n, condQ)
        push!(stale, string(condQ) => rows)
    end
    # nominal (brief's assumed pcg_its = 6) and realistic (worst MEASURED warm-drift row)
    worst(k) = maximum(r.pcg_its for r in last(stale[k]) if r.ok && startswith(r.label, "warm"))
    est4 = warm_solve_estimate(; n, condQ = 1.0e4)
    est6 = warm_solve_estimate(; n, condQ = 1.0e6)
    est4m = warm_solve_estimate(; n, condQ = 1.0e4, pcg_its = worst(1))
    est6m = warm_solve_estimate(; n, condQ = 1.0e6, pcg_its = worst(2))
    prov = (;
        host = gethostname(),
        julia = string(VERSION),
        cpu = Sys.CPU_NAME,
        nthreads_blas = BLAS.get_num_threads(),
        clock_locked = false,
        clock_note = "NOT clock-locked (boost active, therefore OPTIMISTIC)",
        date = string(now()),
    )
    body = "{\"provenance\":" * jsonval(prov) *
        ",\"staleness\":{" * join((jsonval(k) * ":" * jsonval(v) for (k, v) in stale), ",") * "}" *
        ",\"warm_estimate\":[" * jsonval(est4) * "," * jsonval(est6) * "," * jsonval(est4m) * "," * jsonval(est6m) * "]}"
    mkpath(dirname(outpath))
    write(outpath, body)
    println("\nwrote $outpath")
    return outpath
end
