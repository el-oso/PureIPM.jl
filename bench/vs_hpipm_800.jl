# PureIPM vs HPIPM at the REAL problem scale (n=800, m varies).
#
# OSQP is excluded here: at eps=1e-9 it needs ~40 s per solve, which makes the
# sweep unrunnable. Its correctness agreement is covered in test/oracle_tests.jl.
#
#   julia --project=bench bench/vs_hpipm_800.jl
#
# Fair-comparison note: PureIPM is given A (m x n); HPIPM's API takes a formed
# Hessian, so it is given H = A'A + lambda*I and g = c - A'b. That asymmetry IS
# the point — PureIPM exploits the Gram structure that a formed H has discarded.
# H is built OUTSIDE the timed region for HPIPM, so HPIPM is not charged for it.
using PureIPM, LinearAlgebra, Printf, Random, JSON, Dates

BLAS.set_num_threads(1)   # MANDATORY: OpenBLAS spin threads corrupt single-thread timings

const HPIPM_OK = try
    @eval using HPIPM
    true
catch err
    @warn "HPIPM unavailable — reporting PureIPM only" err
    false
end

"""A (m x n) with controlled cond(A); cond(Q)=cond(A)^2 matches the real data."""
function make_A(m, n, condA, seed)
    Random.seed!(seed)
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, n)).Q)[:, 1:m]
    return U * Diagonal(exp10.(range(0, log10(condA); length = m))) * V'
end

median_ms(f, reps) = (
    ts = [(t0 = time_ns(); f(); (time_ns() - t0) / 1.0e6) for _ in 1:reps];
    sort!(ts); ts[(length(ts) + 1) ÷ 2]
)

function run(; n = 800, ms = (100, 200, 400, 600), condA = 1.0e6, lambda = 1.0e-6, reps = 5)
    recs = Any[]
    @printf("n=%d cond(A)=%.0e lambda=%.0e  reps=%d  host=%s\n\n", n, condA, lambda, reps, gethostname())
    @printf(
        "%-5s | %-28s | %-28s | %s\n", "m",
        "PureIPM (given A)", "HPIPM (given H=A'A+lI)", "objective agreement"
    )
    @printf("%-5s | %9s %5s %10s | %9s %5s %10s |\n", "", "ms", "it", "status", "ms", "it", "status")
    for m in ms
        A = make_A(m, n, condA, 42)
        b = randn(m)
        c = zeros(n)
        l = fill(-1.0, n)
        u = fill(1.0, n)

        ws = PureIPM.setup(A, b, c, l, u; opts = PureIPM.Options{Float64}(lambda = lambda))
        st = PureIPM.solve!(ws)
        t_p = median_ms(() -> PureIPM.solve!(PureIPM.setup(A, b, c, l, u; opts = PureIPM.Options{Float64}(lambda = lambda))), reps)

        # HPIPM's API takes a formed Hessian; build it outside the timed region.
        H = Symmetric(A' * A + lambda * I) |> Matrix
        g = c .- A' * b
        obj(x) = 0.5 * dot(x, H * x) + dot(g, x)
        o_p = obj(ws.x)

        rec = Dict(
            "m" => m, "n" => n,
            "pureipm" => Dict(
                "ms" => t_p, "iters" => ws.iters, "status" => string(st),
                "obj" => o_p, "resid" => ws.resid,
                "path" => (ws.woodbury ? "woodbury" : "dense") * "->" * string(ws.path_now),
            ),
        )
        if HPIPM_OK
            idxb = collect(0:(n - 1))
            res = HPIPM.solve(H, g; lb = l, ub = u, idxb = idxb)
            t_h = median_ms(() -> HPIPM.solve(H, g; lb = l, ub = u, idxb = idxb), reps)
            o_h = obj(res.x)
            gap = abs(o_p - o_h) / max(abs(o_h), 1.0)
            rec["hpipm"] = Dict(
                "ms" => t_h, "iters" => res.iterations,
                "status" => string(res.status), "obj" => o_h,
            )
            rec["obj_gap"] = gap
            rec["speedup_vs_hpipm"] = t_h / t_p
            @printf(
                "%-5d | %9.2f %5d %10s | %9.2f %5d %10s | %.2e (%.2fx)\n",
                m, t_p, ws.iters, string(st), t_h, res.iterations, string(res.status), gap, t_h / t_p
            )
        else
            @printf("%-5d | %9.2f %5d %10s | %28s |\n", m, t_p, ws.iters, string(st), "unavailable")
        end
        push!(recs, rec)
    end
    out = Dict(
        "provenance" => Dict(
            "host" => gethostname(), "cpu" => Sys.CPU_NAME,
            "blas_threads" => BLAS.get_num_threads(), "julia" => string(VERSION),
            "timestamp" => string(now()),
        ),
        "n" => n, "condA" => condA, "lambda" => lambda,
        "hpipm_available" => HPIPM_OK, "osqp_excluded_reason" => "~40s/solve at eps=1e-9",
        "results" => recs,
    )
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "vs_hpipm_n800-$(gethostname()).json"), "w") do io
        JSON.print(io, out, 2)
    end
    return out
end

run()
