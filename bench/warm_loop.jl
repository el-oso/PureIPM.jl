# Warm-started repeated-solve loop — the real deployment regime.
#
# Structure fixed (same m, n, sparsity); DATA varies ~20% between solves, which is
# the user's stated cycle-to-cycle change. Tolerance 1e-6 (the shipped setting),
# NOT 1e-9 — benchmarking OSQP at 1e-9 cold is its worst case and unrepresentative.
#
# We measure the SECOND (warm) solve, which is what a control loop actually pays.
#
#   julia --project=bench bench/warm_loop.jl
using PureIPM, LinearAlgebra, Printf, Random, JSON, Dates

BLAS.set_num_threads(1)

const OSQP_OK = try
    @eval using OSQP, SparseArrays
    true
catch
    false
end

function make_A(m, n, condA, seed)
    Random.seed!(seed)
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, n)).Q)[:, 1:m]
    return U * Diagonal(exp10.(range(0, log10(condA); length = m))) * V'
end

"""Perturb VALUES by `rel` in Frobenius norm, keeping structure/dimensions."""
function perturb(A, rel, seed)
    Random.seed!(seed)
    E = randn(size(A))
    return A .+ (rel * norm(A) / norm(E)) .* E
end

med(f, reps) = (ts = [(t0 = time_ns(); f(); (time_ns() - t0) / 1.0e6) for _ in 1:reps]; sort!(ts); ts[(length(ts) + 1) ÷ 2])

function run(; n = 800, m = 200, condA = 1.0e6, lambda = 1.0e-6, tol = 1.0e-6, rel = 0.2, reps = 5)
    A1 = make_A(m, n, condA, 42)
    b1 = randn(m)
    A2 = perturb(A1, rel, 7)
    b2 = b1 .+ (rel * norm(b1) / sqrt(m)) .* randn(m)
    # c = randn(n), NOT zeros: with c = 0 the box is inactive at the optimum and the solve
    # takes 3–4 iterations, which is not the regime warm starting is asked about. A random
    # linear term puts most components on a bound — that active set is exactly what a warm
    # start has to carry, and where it fails to.
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    opts = PureIPM.Options{Float64}(lambda = lambda, tol = tol)

    @printf("n=%d m=%d cond(A)=%.0e tol=%.0e perturbation=%.0f%% (values only)\n\n", n, m, condA, tol, 100rel)

    # --- PureIPM: cold on problem 1, then COLD vs WARM on problem 2
    ws1 = PureIPM.setup(A1, b1, c, l, u; opts)
    PureIPM.solve!(ws1)
    t_cold = med(() -> PureIPM.solve!(PureIPM.setup(A2, b2, c, l, u; opts)), reps)
    wsc = PureIPM.setup(A2, b2, c, l, u; opts)
    PureIPM.solve!(wsc)
    t_warm = med(
        () -> begin
            w = PureIPM.setup(A2, b2, c, l, u; opts)
            PureIPM.set_warmstart!(w, ws1.x, ws1.zl, ws1.zu)
            PureIPM.solve!(w; warmstart = true)
        end, reps
    )
    wsw = PureIPM.setup(A2, b2, c, l, u; opts)
    PureIPM.set_warmstart!(wsw, ws1.x, ws1.zl, ws1.zu)
    PureIPM.solve!(wsw; warmstart = true)

    H2 = Matrix(Symmetric(A2' * A2 + lambda * I))
    g2 = c .- A2' * b2
    obj(x) = 0.5 * dot(x, H2 * x) + dot(g2, x)

    @printf("%-24s %10s %6s %12s %14s\n", "solver", "ms", "iters", "status", "objective")
    @printf("%-24s %10.2f %6d %12s %14.6f\n", "PureIPM cold", t_cold, wsc.iters, string(wsc.status), obj(wsc.x))
    @printf("%-24s %10.2f %6d %12s %14.6f\n", "PureIPM WARM", t_warm, wsw.iters, string(wsw.status), obj(wsw.x))

    rec = Dict(
        "n" => n, "m" => m, "condA" => condA, "tol" => tol, "perturb_rel" => rel,
        "pureipm_cold" => Dict("ms" => t_cold, "iters" => wsc.iters, "status" => string(wsc.status), "obj" => obj(wsc.x)),
        "pureipm_warm" => Dict("ms" => t_warm, "iters" => wsw.iters, "status" => string(wsw.status), "obj" => obj(wsw.x)),
    )

    if OSQP_OK
        P = sparse(H2)
        Ac = sparse(1.0I, n, n)
        function osqp_solve(warm, x0, y0)
            mo = OSQP.Model()
            OSQP.setup!(
                mo; P = P, q = g2, A = Ac, l = l, u = u,
                eps_abs = tol, eps_rel = tol, max_iter = 20_000, verbose = false, warm_start = warm
            )
            warm && OSQP.warm_start!(mo; x = x0, y = y0)
            return OSQP.solve!(mo)
        end
        r1 = osqp_solve(false, nothing, nothing)     # problem-2 cold
        t_oc = med(() -> osqp_solve(false, nothing, nothing), 3)
        r2 = osqp_solve(true, r1.x, r1.y)            # warm from its own prior solve
        t_ow = med(() -> osqp_solve(true, r1.x, r1.y), 3)
        @printf("%-24s %10.2f %6d %12s %14.6f\n", "OSQP cold", t_oc, r1.info.iter, string(r1.info.status), obj(r1.x))
        @printf("%-24s %10.2f %6d %12s %14.6f\n", "OSQP WARM", t_ow, r2.info.iter, string(r2.info.status), obj(r2.x))
        rec["osqp_cold"] = Dict("ms" => t_oc, "iters" => r1.info.iter, "status" => string(r1.info.status), "obj" => obj(r1.x))
        rec["osqp_warm"] = Dict("ms" => t_ow, "iters" => r2.info.iter, "status" => string(r2.info.status), "obj" => obj(r2.x))
    else
        println("OSQP unavailable — skipped")
    end

    rec["provenance"] = Dict("host" => gethostname(), "cpu" => Sys.CPU_NAME, "julia" => string(VERSION), "timestamp" => string(now()))
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "warm_loop-$(gethostname()).json"), "w") do io
        JSON.print(io, rec, 2)
    end
    flush(stdout)
    return rec
end

"""
The measurement behind `set_warmstart!`'s defaults, and behind the README's "correct but
never faster" claim: cold vs warm over a perturbation ladder, and the `delta`/`mu_target`
sweep that chose the defaults. Results land in `results/warm_sweep-<host>.json`.
"""
function sweep(;
        n = 800, m = 200, condA = 1.0e6, tol = 1.0e-8, reps = 3,
        rels = (1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2, 2.0e-1),
        deltas = (1.0e-6, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 3.0e-1, 9.0e-1),
        mus = (1.0e0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4)
    )
    A1 = make_A(m, n, condA, 42)
    Random.seed!(101)
    b1 = randn(m)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    opts = PureIPM.Options{Float64}(tol = tol)
    ws1 = PureIPM.setup(A1, b1, c, l, u; opts)
    PureIPM.solve!(ws1)
    prob(rel) = (perturb(A1, rel, 7), (Random.seed!(202); b1 .+ (rel * norm(b1) / sqrt(m)) .* randn(m)))
    warm(A2, b2, o; kw...) = begin
        w = PureIPM.setup(A2, b2, c, l, u; opts = o)
        PureIPM.set_warmstart!(w, ws1.x, ws1.zl, ws1.zu; kw...)
        PureIPM.solve!(w; warmstart = true)
        w
    end

    @printf("n=%d m=%d cond(A)=%.0e tol=%.0e  seed solve: %s in %d iters\n", n, m, condA, tol, ws1.status, ws1.iters)
    println("\ncold vs warm at the DEFAULT delta/mu_target:")
    println("  rel   cold_it warm_it  cold_ms  warm_ms  warm_status  warm_resid  rel_dx")
    ladder = Any[]
    for rel in rels
        A2, b2 = prob(rel)
        wc = PureIPM.setup(A2, b2, c, l, u; opts)
        PureIPM.solve!(wc)
        w = warm(A2, b2, opts)
        tc = med(() -> PureIPM.solve!(PureIPM.setup(A2, b2, c, l, u; opts)), reps)
        tw = med(() -> warm(A2, b2, opts), reps)
        dx = norm(w.x - wc.x) / norm(wc.x)
        @printf(
            "%.0e %6d %8d %8.1f %8.1f  %-11s %.2e  %.2e\n",
            rel, wc.iters, w.iters, tc, tw, w.status, w.resid, dx
        )
        push!(
            ladder, Dict(
                "rel" => rel, "cold_iters" => wc.iters, "warm_iters" => w.iters,
                "cold_ms" => tc, "warm_ms" => tw, "warm_status" => string(w.status),
                "warm_resid" => w.resid, "rel_dx" => dx,
            )
        )
    end

    println("\ndelta / mu_target sweep (warm_iters / status, at rel = 1e-4, 1e-2, 2e-1):")
    grid = Any[]
    for delta in deltas, mt in mus
        @printf("  delta=%.0e mu_target=%.0e |", delta, mt)
        row = Any[]
        for rel in (1.0e-4, 1.0e-2, 2.0e-1)
            A2, b2 = prob(rel)
            w = warm(A2, b2, opts; delta, mu_target = mt)
            @printf(" %2d %-8s |", w.iters, w.status)
            push!(row, Dict("rel" => rel, "iters" => w.iters, "status" => string(w.status)))
        end
        println()
        push!(grid, Dict("delta" => delta, "mu_target" => mt, "runs" => row))
    end

    rec = Dict(
        "n" => n, "m" => m, "condA" => condA, "tol" => tol,
        "mu0_cold" => PureIPM._mu_cold(ws1), "ladder" => ladder, "grid" => grid,
        "provenance" => Dict("host" => gethostname(), "cpu" => Sys.CPU_NAME, "julia" => string(VERSION), "timestamp" => string(now())),
    )
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "warm_sweep-$(gethostname()).json"), "w") do io
        JSON.print(io, rec, 2)
    end
    flush(stdout)
    return rec
end

run()
println()
sweep()
