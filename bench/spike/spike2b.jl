# Task 2b — real warm-restart Theta trajectory + PCG counts against it.
# Throwaway spike. Reference IPM uses DIRECT F64 solves; PCG is only *measured* against
# the trajectory it produces, never used to drive it.

include(joinpath(@__DIR__, "spike.jl"))   # make_Q, build_f32!, wmul!, precond!, pcg!, jsonval

# ---------------------------------------------------------------- reference IPM (direct F64)

"""Factor M = Q + Diag(Theta) in F64. Returns the Cholesky factor or `nothing` on breakdown."""
function factor_f64!(M, Q, Θ)
    n = size(Q, 1)
    @inbounds for j in 1:n
        for i in 1:n
            M[i, j] = Q[i, j]
        end
        M[j, j] += Θ[j]
    end
    try
        PureBLAS.potrf!(M; uplo = 'L')
        return M
    catch e
        e isa PosDefException || rethrow()
        return nothing
    end
end

function solve_chol!(x, L, b)
    copyto!(x, b)
    PureBLAS.trsv!(L, x; uplo = 'L', trans = 'N')
    PureBLAS.trsv!(L, x; uplo = 'L', trans = 'T')
    return x
end

"""fraction-to-boundary over g, t, zl, zu."""
function ftb(g, t, zl, zu, dg, dt, dzl, dzu; τ = 0.995)
    α = 1.0
    @inbounds for i in eachindex(g)
        dg[i] < 0 && (α = min(α, -τ * g[i] / dg[i]))
        dt[i] < 0 && (α = min(α, -τ * t[i] / dt[i]))
        dzl[i] < 0 && (α = min(α, -τ * zl[i] / dzl[i]))
        dzu[i] < 0 && (α = min(α, -τ * zu[i] / dzu[i]))
    end
    return α
end

"""
Box-QP  min ½xᵀQx + cᵀx  s.t.  l ≤ x ≤ u,  by Mehrotra predictor-corrector with
DIRECT F64 Newton solves. `gondzio=true` adds one extra centrality correction (a 3rd solve).
Returns the solution plus the per-iteration Theta trajectory and affine RHS.
"""
function ipm(
        Q, c, l, u; x0 = nothing, zl0 = nothing, zu0 = nothing,
        mu_tol = nothing, maxit = 100, gondzio = false, verbose = false, push = 1.0e-6
    )
    n = length(c)
    x = isnothing(x0) ? (l .+ u) ./ 2 : clamp.(x0, l .+ push, u .- push)
    zl = isnothing(zl0) ? ones(n) : max.(zl0, push)
    zu = isnothing(zu0) ? ones(n) : max.(zu0, push)

    M = Matrix{Float64}(undef, n, n)
    g = similar(x); t = similar(x); rd = similar(x); rcl = similar(x); rcu = similar(x)
    Θ = similar(x); rhs = similar(x); dx = similar(x); dzl = similar(x); dzu = similar(x)
    dxa = similar(x); dzla = similar(x); dzua = similar(x); tmp = similar(x)
    cn = 1.0 + norm(c)

    Θs = Vector{Float64}[]
    rhss = Vector{Float64}[]
    mus = Float64[]
    nsolves = 0
    its = 0
    for k in 1:maxit
        its = k
        @. g = x - l
        @. t = u - x
        PureBLAS.symv!(rd, Q, x; uplo = 'L')
        @. rd += c - zl + zu
        @. rcl = g * zl
        @. rcu = t * zu
        mu = (sum(rcl) + sum(rcu)) / (2n)
        push!(mus, mu)
        rdn = norm(rd) / cn
        verbose && @printf("  it %2d  mu=%.3e  |rd|/(1+|c|)=%.3e\n", k, mu, rdn)
        if rdn <= 1.0e-8 && mu <= mu_tol
            its = k - 1
            break
        end

        @. Θ = zl / g + zu / t
        push!(Θs, copy(Θ))
        L = factor_f64!(M, Q, Θ)
        isnothing(L) && error("F64 potrf breakdown at iteration $k")

        # --- affine (predictor): ctl = -rcl, ctu = -rcu
        @. rhs = -rd + (-rcl) / g - (-rcu) / t
        push!(rhss, copy(rhs))
        solve_chol!(dxa, L, rhs); nsolves += 1
        @. dzla = (-rcl - zl * dxa) / g
        @. dzua = (-rcu - zu * (-dxa)) / t
        αa = ftb(g, t, zl, zu, dxa, -dxa, dzla, dzua)
        mu_aff = (
            sum((g .+ αa .* dxa) .* (zl .+ αa .* dzla)) +
                sum((t .- αa .* dxa) .* (zu .+ αa .* dzua))
        ) / (2n)
        σ = min(1.0, (mu_aff / mu)^3)

        # --- corrector
        @. tmp = σ * mu - rcl - dxa * dzla                      # ctl
        @. rhs = -rd + tmp / g
        @. tmp = σ * mu - rcu - (-dxa) * dzua                   # ctu
        @. rhs -= tmp / t
        solve_chol!(dx, L, rhs); nsolves += 1
        @. dzl = (σ * mu - rcl - dxa * dzla - zl * dx) / g
        @. dzu = (σ * mu - rcu + dxa * dzua + zu * dx) / t
        α = ftb(g, t, zl, zu, dx, -dx, dzl, dzu)

        # --- optional single Gondzio centrality correction (one extra solve)
        if gondzio
            αh = min(1.0, 1.5α + 0.3)
            βmin, βmax = 0.1, 10.0
            lo, hi = βmin * σ * mu, βmax * σ * mu
            gd = 0.0
            @inbounds for i in eachindex(g)
                vl = (g[i] + αh * dx[i]) * (zl[i] + αh * dzl[i])
                vu = (t[i] - αh * dx[i]) * (zu[i] + αh * dzu[i])
                cl = vl < lo ? lo - vl : (vl > hi ? max(hi - vl, -hi) : 0.0)
                cu = vu < lo ? lo - vu : (vu > hi ? max(hi - vu, -hi) : 0.0)
                rhs[i] = cl / g[i] - cu / t[i]
                tmp[i] = cl
                gd += abs(cl) + abs(cu)
            end
            if gd > 0
                ctl_e = copy(tmp)
                ctu_e = similar(tmp)
                @inbounds for i in eachindex(g)
                    vu = (t[i] - αh * dx[i]) * (zu[i] + αh * dzu[i])
                    ctu_e[i] = vu < lo ? lo - vu : (vu > hi ? max(hi - vu, -hi) : 0.0)
                end
                dxc = solve_chol!(similar(dx), L, rhs); nsolves += 1
                dzlc = @. (ctl_e - zl * dxc) / g
                dzuc = @. (ctu_e + zu * dxc) / t
                dx2 = dx .+ dxc
                dzl2 = dzl .+ dzlc
                dzu2 = dzu .+ dzuc
                α2 = ftb(g, t, zl, zu, dx2, -dx2, dzl2, dzu2)
                if α2 > α
                    copyto!(dx, dx2); copyto!(dzl, dzl2); copyto!(dzu, dzu2)
                    α = α2
                end
            end
        end

        @. x += α * dx
        @. zl += α * dzl
        @. zu += α * dzu
    end
    return (; x, zl, zu, its, mus, Θs, rhss, nsolves)
end

# ---------------------------------------------------------------- sanity check

function sanity()
    n = 5
    Q = Matrix(2.0I, n, n)
    c = fill(-2.0, n)
    l = fill(-10.0, n); u = fill(0.5, n)
    r = ipm(Q, c, l, u; mu_tol = 1.0e-12)
    err = maximum(abs, r.x .- 0.5)
    @printf("SANITY  Q=2I c=-2 l=-10 u=0.5 -> max|x-0.5| = %.3e  (its=%d)\n", err, r.its)
    return (; err, its = r.its, ok = err < 1.0e-7)
end

# ---------------------------------------------------------------- warm-restart study

const DELTAS = (1.0e-4, 1.0e-3, 1.0e-2)

function warm_study(; n = 800, condQ = 1.0e6, seed = 42, gondzio = false, push = 1.0e-6)
    Q = make_Q(n, condQ, seed)
    Random.seed!(seed + 11)
    l = fill(-1.0, n); u = fill(1.0, n)
    c = randn(n) .* 10
    cold = ipm(Q, c, l, u; mu_tol = 1.0e-14, gondzio)
    mu_tol = cold.mus[end] * 10          # warm restarts must reach the cold solve's accuracy
    @printf(
        "cond=%.0e gondzio=%s COLD its=%d  mu_final=%.2e  solves=%d\n",
        condQ, gondzio, cold.its, cold.mus[end], cold.nsolves
    )
    out = []
    for δ in DELTAS
        Random.seed!(round(Int, -log10(δ)) * 1000 + seed)
        c2 = c .+ δ .* randn(n) .* norm(c) / sqrt(n)
        w = ipm(Q, c2, l, u; x0 = cold.x, zl0 = cold.zl, zu0 = cold.zu, mu_tol, gondzio, push)
        @printf(
            "  delta=%.0e  WARM its=%d  solves=%d  mu: %.2e -> %.2e\n",
            δ, w.its, w.nsolves, w.mus[1], w.mus[end]
        )
        push!(out, (; δ, warm_its = w.its, nsolves = w.nsolves, Θs = w.Θs, rhss = w.rhss, mus = w.mus))
    end
    return (; Q, cold_its = cold.its, cold_solves = cold.nsolves, warms = out)
end

"""PCG counts against the REAL trajectory, frozen vs matched preconditioner."""
function pcg_on_trajectory(Q, Θs, rhss; tol = 1.0e-10)
    n = size(Q, 1)
    L32 = Matrix{Float32}(undef, n, n)
    w32 = Vector{Float32}(undef, n)
    x = zeros(n); r = similar(x); z = similar(x); p = similar(x); Ap = similar(x)
    frozen = Int[]; matched = Int[]; resf = Float64[]; resm = Float64[]
    build_f32!(L32, Q, Θs[1]) || error("F32 potrf breakdown on Theta[1]")
    L1 = copy(L32)
    for k in eachindex(Θs)
        b = rhss[k]
        copyto!(L32, L1)
        push!(frozen, pcg!(x, Q, Θs[k], b, L32, w32, r, z, p, Ap; tol))
        wmul!(Ap, Q, Θs[k], x); push!(resf, norm(Ap .- b) / norm(b))
        build_f32!(L32, Q, Θs[k]) || error("F32 potrf breakdown at k=$k")
        push!(matched, pcg!(x, Q, Θs[k], b, L32, w32, r, z, p, Ap; tol))
        wmul!(Ap, Q, Θs[k], x); push!(resm, norm(Ap .- b) / norm(b))
    end
    return (; frozen, matched, resf, resm)
end

# ---------------------------------------------------------------- kernel timings

function kernel_times(Q)
    n = size(Q, 1)
    Θ = fill(1.0, n)
    L32 = Matrix{Float32}(undef, n, n)
    w32 = Vector{Float32}(undef, n)
    x = randn(n); y = zeros(n)
    t_fact = median(@benchmark build_f32!($L32, $Q, $Θ) samples = 20 evals = 1).time / 1.0e6
    t_symv = (@belapsed PureBLAS.symv!($y, $Q, $x; uplo = 'L')) * 1.0e3
    t_pre = (@belapsed precond!($y, $L32, $w32, $x)) * 1.0e3
    return (; t_fact, t_symv, t_pre, t_pcg_it = t_symv + t_pre)
end

# ponytail: the brief mandates a 1e-6 interior push; that push alone resets mu to ~1e-6, so the
# "warm" solve re-traverses ~9 decades. This probe asks whether a gentler push is the real lever.
function push_probe(; n = 800, condQ = 1.0e6)
    out = []
    for push in (1.0e-6, 1.0e-8, 1.0e-10)
        st = warm_study(; n, condQ, gondzio = false, push)
        for w in st.warms
            pc = pcg_on_trajectory(st.Q, w.Θs, w.rhss; tol = 1.0e-10)
            @printf(
                "  PUSH=%.0e delta=%.0e its=%d mu0=%.2e frozen=%s matched=%s\n",
                push, w.δ, w.warm_its, w.mus[1], string(pc.frozen), string(pc.matched)
            )
            push!(
                out, (;
                    push, delta = w.δ, warm_its = w.warm_its, mu0 = w.mus[1],
                    frozen = pc.frozen, matched = pc.matched,
                )
            )
        end
    end
    return out
end

# ---------------------------------------------------------------- driver

function run2b(outpath::AbstractString; n = 800)
    s = sanity()
    s.ok || error("reference IPM FAILED sanity check")
    results = []
    Qref = nothing
    for condQ in (1.0e4, 1.0e6), gz in (false, true)
        st = warm_study(; n, condQ, gondzio = gz)
        Qref = st.Q
        warms = []
        for w in st.warms
            row = Any[]
            for tol in (1.0e-10, 1.0e-8)
                pc = pcg_on_trajectory(st.Q, w.Θs, w.rhss; tol)
                @printf(
                    "    cond=%.0e gz=%d delta=%.0e tol=%.0e  frozen=%s  matched=%s\n",
                    condQ, gz, w.δ, tol, string(pc.frozen), string(pc.matched)
                )
                push!(
                    row, (;
                        tol,
                        frozen = pc.frozen, matched = pc.matched,
                        frozen_max = maximum(pc.frozen), matched_max = maximum(pc.matched),
                        frozen_sum = sum(pc.frozen), matched_sum = sum(pc.matched),
                        res_frozen_max = maximum(pc.resf), res_matched_max = maximum(pc.resm),
                    )
                )
            end
            push!(
                warms, (;
                    delta = w.δ, warm_its = w.warm_its, nsolves = w.nsolves,
                    solves_per_it = w.nsolves / max(w.warm_its, 1), pcg = row,
                )
            )
        end
        push!(results, (; condQ, gondzio = gz, cold_its = st.cold_its, cold_solves = st.cold_solves, warms))
    end
    pp = push_probe(; n, condQ = 1.0e6)
    kt = kernel_times(Qref)
    @printf(
        "\nhost=%s  t_fact(F32)=%.3f  t_symv=%.3f  t_pre=%.3f  t_pcg_it=%.3f ms\n",
        gethostname(), kt.t_fact, kt.t_symv, kt.t_pre, kt.t_pcg_it
    )
    prov = (;
        host = gethostname(), julia = string(VERSION), cpu = Sys.CPU_NAME,
        nthreads_blas = BLAS.get_num_threads(), n, date = string(now()),
    )
    body = "{\"provenance\":" * jsonval(prov) *
        ",\"sanity\":" * jsonval((; err = s.err, its = s.its, ok = s.ok)) *
        ",\"kernels\":" * jsonval(kt) *
        ",\"push_probe\":" * jsonval(pp) *
        ",\"results\":" * jsonval(results) * "}"
    mkpath(dirname(outpath))
    write(outpath, body)
    println("wrote $outpath")
    return (; sanity = s, results, kernels = kt)
end

jsonval(x::Tuple) = "[" * join(jsonval.(collect(x)), ",") * "]"
