# Fixed iteration budget: what error and what time after N iterations?
#
# This is the practical "anytime" characterization — an IPM iterate is strictly
# inside the bounds by construction, so a capped run always returns a FEASIBLE
# answer; only optimality degrades.
#
#   julia --project=bench bench/iter_budget.jl
using PureIPM, LinearAlgebra, Printf, Random, JSON, Dates

BLAS.set_num_threads(1)

function make_A(m, n, condA, seed)
    Random.seed!(seed)
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, n)).Q)[:, 1:m]
    return U * Diagonal(exp10.(range(0, log10(condA); length = m))) * V'
end

med(f, reps) = (ts = [(t0 = time_ns(); f(); (time_ns() - t0) / 1.0e6) for _ in 1:reps]; sort!(ts); ts[(length(ts) + 1) ÷ 2])

function run(;
        n = 800, ms = (100, 200, 400, 600), condA = 1.0e6, lambda = 1.0e-6,
        budgets = (3, 5, 10), reps = 5
    )
    recs = Any[]
    @printf("n=%d cond(A)=%.0e lambda=%.0e  host=%s\n", n, condA, lambda, gethostname())
    @printf("Iterate is always strictly feasible; only optimality degrades.\n\n")
    @printf("%-5s %-10s %-8s %8s %6s %12s %13s\n", "m", "path", "budget", "ms", "used", "status", "rel_resid")
    flush(stdout)
    for m in ms
        A = make_A(m, n, condA, 42)
        b = randn(m)
        c = zeros(n)
        l = fill(-1.0, n)
        u = fill(1.0, n)
        for path in (:auto, :woodbury)
            for bud in budgets
                o = PureIPM.Options{Float64}(lambda = lambda, max_iter = bud, force_path = path)
                ws = PureIPM.setup(A, b, c, l, u; opts = o)
                st = PureIPM.solve!(ws)
                t = med(() -> PureIPM.solve!(PureIPM.setup(A, b, c, l, u; opts = o)), reps)
                @printf(
                    "%-5d %-10s %-8d %8.2f %6d %12s %13.3e\n",
                    m, string(path), bud, t, ws.iters, string(st), ws.resid
                )
                flush(stdout)
                push!(
                    recs, Dict(
                        "m" => m, "n" => n, "path" => string(path), "budget" => bud,
                        "ms" => t, "iters_used" => ws.iters, "status" => string(st),
                        "resid" => ws.resid, "ms_per_iter" => t / max(ws.iters, 1),
                    )
                )
            end
        end
        println()
        flush(stdout)
    end
    out = Dict(
        "provenance" => Dict(
            "host" => gethostname(), "cpu" => Sys.CPU_NAME,
            "blas_threads" => BLAS.get_num_threads(), "julia" => string(VERSION),
            "timestamp" => string(now()),
        ),
        "n" => n, "condA" => condA, "lambda" => lambda, "results" => recs,
    )
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "iter_budget-$(gethostname()).json"), "w") do io
        JSON.print(io, out, 2)
    end
    return out
end

run()
