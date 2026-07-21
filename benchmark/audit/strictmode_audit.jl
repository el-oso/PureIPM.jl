# StrictMode gate for PureIPM's hot path (design spec §10).
#
# `solve!` is measured allocation-free once the workspace is warm (test/mehrotra_tests.jl's
# `@allocated solve! == 0`); this script re-establishes that guarantee through StrictMode's own
# assertion mechanism, with checks GENUINELY ON, and then sweeps the module with `audit`.
#
# `@assert_noalloc` runs in EMPIRICAL mode (`static = false`), not the default static AllocCheck
# all-paths proof: `solve!` reaches PureBLAS's `trsm!`/`potrf!` scratch buffers, which are grown
# lazily and then cached (`if size(cache) < needed; grow!; end`). That growth branch survives in
# the compiled code no matter how warm the buffer is, so a static proof reports it as an
# allocation site forever — the same false-positive class PureSparse's audit documents. The
# guarantee actually wanted here is "zero allocations in warmed steady state", which is what
# `static = false` checks.
#
# Run:
#   julia --project=benchmark/audit benchmark/audit/strictmode_audit.jl
using PureIPM, StrictMode, LinearAlgebra, Random
using AllocCheck, JET   # StrictMode's analysis backend is a weak-dep extension — load it

# NON-NEGOTIABLE: with checks disabled every @assert_* expands to the bare call and this run
# passes VACUOUSLY, byte-identical to a genuine clean run. Nothing in the findings distinguishes
# the two, so assert the preferences before believing anything below.
StrictMode.checks_enabled() ||
    error("audit would be vacuous: checks are disabled — set [preferences.StrictMode] checks_enabled=true")
StrictMode.backend_available() ||
    error("AllocCheck/JET backend not loaded — need `using AllocCheck, JET`")
println(
    "checks_enabled = ", StrictMode.checks_enabled(),
    "  analysis_mode = ", StrictMode.analysis_mode(),
    "  backend_available = ", StrictMode.backend_available()
)

# Representative dense-path problem: m > n, spectrum-controlled A (spec §11 — `M*M' + nI` has
# cond ≈ 4 and makes the KKT path vacuous), finite bounds, an interior optimum.
rng = MersenneTwister(11)
m, n = 120, 60
U = Matrix(qr(randn(rng, m, n)).Q)[:, 1:n]
V = Matrix(qr(randn(rng, n, n)).Q)
A = U * Diagonal(exp10.(range(0, -3; length = n))) * V'
b = randn(rng, m)
c = 0.1 .* randn(rng, n)
l = fill(-1.0, n)
u = fill(1.0, n)

# The `let` is load-bearing, not style: `@assert_noalloc` binds each argument to a temporary and
# measures a closure over it. At script top level those temporaries are NON-const globals, whose
# capture boxes — a measured 16 B per call, which the macro then escalates to AllocCheck and
# reports as 282 solver "allocation sites". That is the binding, not the solver: inside a `let`
# the temporaries are locals and the same call measures 0 B (verified both ways).
let ws = setup(A, b, c, l, u; opts = Options{Float64}(max_iter = 30, force_path = :dense))
    status = solve!(ws)          # warm up: compile everything, reach steady state
    println("warm-up solve!: status = ", status, ", iters = ", ws.iters)
    status === PureIPM.OPTIMAL ||
        error("audit problem is not representative: solve! returned $status after $(ws.iters) iterations")

    println("Auditing PureIPM.solve!(::Workspace{Float64}) — allocation-free in warmed steady state...")
    @assert_noalloc static = false solve!(ws)

    println("Auditing PureIPM.solve!(::Workspace{Float64}) — type-stable...")
    @assert_typestable solve!(ws)
end

println("Module sweep (StrictMode.audit):")
exit(nfailures(audit(PureIPM; format = :json, mode = :fast)))
