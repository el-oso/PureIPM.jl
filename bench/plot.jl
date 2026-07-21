# Reads bench/results/*.json ONLY. Never re-runs a benchmark — regenerating a plot is not a
# reason to re-measure (BlazingPorts convention: save once, plot from the saved sample forever).
#
# Run with:  julia --project=bench bench/plot.jl
using JSON
using UnicodePlots
using Printf

const RESULTS_DIR = joinpath(@__DIR__, "results")

_load(name_prefix::AbstractString) =
    [
    JSON.parsefile(joinpath(RESULTS_DIR, f))
        for f in readdir(RESULTS_DIR) if startswith(f, name_prefix) && endswith(f, ".json")
]

function plot_msweep()
    files = _load("msweep-")
    isempty(files) && (println("no bench/results/msweep-*.json found — run bench/run_bench.jl first"); return)
    for doc in files
        host = doc["provenance"]["host"]
        rows = doc["results"]
        ms = [r["m"] for r in rows]
        t = [r["median_ms"] for r in rows]
        println(
            lineplot(
                ms, t; title = "PureIPM m-sweep (n=$(doc["n"]), cond(A)=$(doc["condA"]), host=$host)",
                xlabel = "m", ylabel = "median ms", width = 60, height = 15
            )
        )
        println()
        @printf("%-6s %-10s %-10s %-10s %-24s %-8s\n", "m", "median_ms", "iters", "status", "path", "switched")
        for r in rows
            @printf(
                "%-6d %-10.3f %-10d %-10s %-24s %-8s\n",
                r["m"], r["median_ms"], r["iters"], r["status"],
                "$(r["path_initial"])->$(r["path_final"])", string(r["path_switched"])
            )
        end
        println()
    end
    return nothing
end

function plot_vs_hpipm()
    files = _load("vs_hpipm-")
    isempty(files) && (println("no bench/results/vs_hpipm-*.json found — run bench/run_bench.jl first"); return)
    for doc in files
        host = doc["provenance"]["host"]
        rows = doc["results"]
        ms = [r["m"] for r in rows]
        pure_t = [r["pureipm"]["ms"] for r in rows]

        plt = lineplot(
            ms, pure_t; name = "PureIPM", title = "PureIPM vs HPIPM vs OSQP (n=$(doc["n"]), host=$host)",
            xlabel = "m", ylabel = "median ms", width = 60, height = 15
        )
        if doc["hpipm_available"]
            hpipm_t = [isnothing(r["hpipm"]) ? NaN : r["hpipm"]["ms"] for r in rows]
            lineplot!(plt, ms, hpipm_t; name = "HPIPM")
        end
        if doc["osqp_available"]
            osqp_t = [isnothing(r["osqp"]) ? NaN : r["osqp"]["ms"] for r in rows]
            lineplot!(plt, ms, osqp_t; name = "OSQP")
        end
        println(plt)
        println()

        @printf(
            "%-6s %-24s %-24s %-24s\n", "m", "PureIPM ms/status/gap", "HPIPM ms/status/gap",
            "OSQP ms/status/gap"
        )
        for r in rows
            p = r["pureipm"]
            h = r["hpipm"]
            o = r["osqp"]
            pstr = @sprintf("%.3f/%s/%.1e", p["ms"], p["status"], p["obj_gap"])
            hstr = isnothing(h) ? "skip" : @sprintf("%.3f/%s/%.1e", h["ms"], h["status"], h["obj_gap"])
            ostr = isnothing(o) ? "skip" : @sprintf("%.3f/%s/%.1e", o["ms"], o["status"], o["obj_gap"])
            @printf("%-6d %-24s %-24s %-24s\n", r["m"], pstr, hstr, ostr)
        end
        println()
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    plot_msweep()
    plot_vs_hpipm()
end
