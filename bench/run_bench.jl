# PureIPM.jl benchmark suite (Task 11).
#
# Run with:   julia --project=bench bench/run_bench.jl
# or interactively:
#   julia --project=bench
#   julia> include("bench/run_bench.jl"); run_msweep(); run_vs_hpipm()
#
# BLAS.set_num_threads(1) is MANDATORY before any timing: OpenBLAS's idle worker threads
# spin-wait and contend with the single-threaded code being measured. Forgetting this once
# already corrupted a measurement by 2.4x and inverted a design conclusion. Set once, here,
# before anything else runs.
using LinearAlgebra
BLAS.set_num_threads(1)

using PureIPM
using BenchmarkTools
using JSON
using Random
using SparseArrays
using Dates

# HPIPM and OSQP degrade gracefully: HPIPM needs its vendored `libhpipm.so` installed via
# `julia setup.jl` in the HPIPM.jl repo (see bench/README.md) which may not have been done on
# every machine/depot; OSQP is registered and normally just works, but the same wrapping keeps
# both oracles to the same "never fail the run" contract as test/oracle_tests.jl.
const HPIPM_AVAILABLE = try
    import HPIPM
    true
catch err
    @warn "HPIPM unavailable; vs-HPIPM rows will skip it" exception = (err, catch_backtrace())
    false
end

const OSQP_AVAILABLE = try
    import OSQP
    true
catch err
    @warn "OSQP unavailable; vs-HPIPM rows will skip it" exception = (err, catch_backtrace())
    false
end

const N_FIXED = 800
const M_SWEEP = (100, 150, 200, 250, 300, 400, 600)
const COND_A = 1.0e6
const LAMBDA = 1.0e-6
const TOL = 1.0e-8
const SAMPLES = 8   # BenchmarkTools samples=N, evals=1 — fixed count, not auto-tuned (n=800 is slow)

"""
    provenance() -> NamedTuple

Host, CPU, thread counts, Julia version, timestamp — embedded in every result JSON so a
number can never be read without knowing where it came from.
"""
provenance() = (;
    host = gethostname(),
    cpu = Sys.CPU_NAME,
    cpu_threads = Sys.CPU_THREADS,
    blas_threads = BLAS.get_num_threads(),
    julia_version = string(VERSION),
    timestamp = string(now()),
)

"""Realistic ill-conditioned A (m x n), cond(A) ~= condA, built from QR factors — the same
construction used throughout test/mehrotra_tests.jl."""
function make_A(m::Int, n::Int, condA::Real, seed::Int)
    Random.seed!(seed)
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    return U * Diagonal(exp10.(range(0, log10(condA); length = m))) * V'
end

function _write_json(name::AbstractString, obj)
    mkpath(joinpath(@__DIR__, "results"))
    path = joinpath(@__DIR__, "results", "$(name)-$(gethostname()).json")
    open(path, "w") do io
        JSON.print(io, obj)
    end
    println("wrote $path")
    return path
end

"""
    run_msweep(; kwargs...) -> NamedTuple

THE GATE. n=800 fixed, m sweeping across `M_SWEEP`, cond(A)=1e6, lambda=1e-6, tol=1e-8.
For each m: median solve! time (fresh `setup` per BenchmarkTools sample, so factorization is
included but problem construction is not), iterations, status, residual, initial/final KKT
path, whether the hybrid switched paths, and factorization count. Writes
`bench/results/msweep-<host>.json`.
"""
function run_msweep(;
        n = N_FIXED, ms = M_SWEEP, condA = COND_A, lambda = LAMBDA, tol = TOL,
        samples = SAMPLES, seed = 42
    )
    rows = []
    for m in ms
        A = make_A(m, n, condA, seed)
        Random.seed!(seed + 1)
        b = randn(m)
        c = randn(n)
        l = fill(-1.0, n)
        u = fill(1.0, n)
        opts = Options{Float64}(; lambda, tol)

        ws = setup(A, b, c, l, u; opts)   # warm-up: compiles + gives a representative diagnostic
        solve!(ws)
        diag = diagnostics(ws)

        trial = @benchmark solve!(w2) setup = (w2 = setup($A, $b, $c, $l, $u; opts = $opts)) evals = 1 samples = samples
        med_ms = BenchmarkTools.median(trial).time / 1.0e6

        row = (;
            m, n, median_ms = med_ms, iters = diag.iters, status = string(diag.status),
            resid = diag.resid, path_initial = string(diag.path_initial),
            path_final = string(diag.path_final), path_switched = diag.path_switched,
            factorizations = diag.factorizations,
        )
        push!(rows, row)
        println(
            "m=$m  median=$(round(med_ms; digits = 3))ms  iters=$(diag.iters)  " *
                "status=$(diag.status)  resid=$(diag.resid)  " *
                "path=$(diag.path_initial)->$(diag.path_final)  switched=$(diag.path_switched)"
        )
    end
    out = (; provenance = provenance(), n, condA, lambda, tol, samples, results = rows)
    _write_json("msweep", out)
    return out
end

"""½xᵀHx + gᵀx — the objective functional PureIPM/HPIPM/OSQP are (implicitly) all minimizing."""
_obj(H, g, x) = 0.5 * dot(x, H * x) + dot(g, x)

"""
    run_vs_hpipm(; kwargs...) -> NamedTuple

The headline comparison. Same problems as `run_msweep`. PureIPM is given `A`; HPIPM and OSQP
are given the equivalent formed `H = AᵀA + lambda*I`, `g = c - Aᵀb`. Each solver's median time,
iteration count, status, and ACHIEVED OBJECTIVE are recorded, plus `obj_gap` — the relative
gap to the best (lowest) objective found among the solvers that ran — so a speed win can never
silently hide an accuracy loss. Writes `bench/results/vs_hpipm-<host>.json`.
"""
function run_vs_hpipm(;
        n = N_FIXED, ms = M_SWEEP, condA = COND_A, lambda = LAMBDA, tol = TOL,
        samples = SAMPLES, seed = 42
    )
    rows = []
    for m in ms
        A = make_A(m, n, condA, seed)
        Random.seed!(seed + 1)
        b = randn(m)
        c = randn(n)
        l = fill(-1.0, n)
        u = fill(1.0, n)
        H = A' * A + lambda * I
        g = c - A' * b

        # --- PureIPM: given A ---
        opts = Options{Float64}(; lambda, tol)
        ws = setup(A, b, c, l, u; opts)
        solve!(ws)
        pure_trial = @benchmark solve!(w2) setup = (w2 = setup($A, $b, $c, $l, $u; opts = $opts)) evals = 1 samples = samples
        pure = (;
            ms = BenchmarkTools.median(pure_trial).time / 1.0e6, iters = ws.iters,
            status = string(ws.status), obj = _obj(H, g, ws.x),
        )

        # --- HPIPM: given (H, g) ---
        hpipm = if HPIPM_AVAILABLE
            try
                res = HPIPM.solve(H, g; lb = l, ub = u)
                trial = @benchmark HPIPM.solve($H, $g; lb = $l, ub = $u) evals = 1 samples = samples
                (;
                    ms = BenchmarkTools.median(trial).time / 1.0e6, iters = res.iterations,
                    status = string(res.status), obj = _obj(H, g, res.x),
                )
            catch err
                @warn "HPIPM solve failed at m=$m" exception = (err, catch_backtrace())
                nothing
            end
        else
            nothing
        end

        # --- OSQP: given (H, g); constraint matrix is the identity (pure box) ---
        osqp = if OSQP_AVAILABLE
            try
                Hs = sparse(H)
                Is = sparse(1.0I, n, n)
                model = OSQP.Model()
                OSQP.setup!(
                    model; P = Hs, q = g, A = Is, l = l, u = u,
                    eps_abs = 1.0e-9, eps_rel = 1.0e-9, max_iter = 100_000, verbose = false
                )
                res = OSQP.solve!(model)
                trial = @benchmark begin
                    m2 = OSQP.Model()
                    OSQP.setup!(
                        m2; P = Hs, q = g, A = Is, l = l, u = u,
                        eps_abs = 1.0e-9, eps_rel = 1.0e-9, max_iter = 100_000, verbose = false
                    )
                    OSQP.solve!(m2)
                end setup = (Hs = $Hs; g = $g; Is = $Is; l = $l; u = $u) evals = 1 samples = samples
                (;
                    ms = BenchmarkTools.median(trial).time / 1.0e6, iters = res.info.iter,
                    status = string(res.info.status), obj = _obj(H, g, res.x),
                )
            catch err
                @warn "OSQP solve failed at m=$m" exception = (err, catch_backtrace())
                nothing
            end
        else
            nothing
        end

        objs = filter(!isnothing, [pure.obj, isnothing(hpipm) ? nothing : hpipm.obj, isnothing(osqp) ? nothing : osqp.obj])
        best_obj = minimum(objs)
        gap(solver) = isnothing(solver) ? nothing : abs(solver.obj - best_obj) / max(abs(best_obj), 1.0)

        row = (;
            m, n,
            pureipm = merge(pure, (; obj_gap = gap(pure))),
            hpipm = isnothing(hpipm) ? nothing : merge(hpipm, (; obj_gap = gap(hpipm))),
            osqp = isnothing(osqp) ? nothing : merge(osqp, (; obj_gap = gap(osqp))),
        )
        push!(rows, row)
        println(
            "m=$m  PureIPM=$(round(pure.ms; digits = 3))ms/$(pure.status)/gap=$(gap(pure))  " *
                (isnothing(hpipm) ? "HPIPM=skip  " : "HPIPM=$(round(hpipm.ms; digits = 3))ms/$(hpipm.status)/gap=$(gap(hpipm))  ") *
                (isnothing(osqp) ? "OSQP=skip" : "OSQP=$(round(osqp.ms; digits = 3))ms/$(osqp.status)/gap=$(gap(osqp))")
        )
    end
    out = (;
        provenance = provenance(), n, condA, lambda, tol, samples,
        hpipm_available = HPIPM_AVAILABLE, osqp_available = OSQP_AVAILABLE, results = rows,
    )
    _write_json("vs_hpipm", out)
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_msweep()
    run_vs_hpipm()
end
