@testitem "strictmode: KKT contract + hot-path guarantees" tags = [:checks] begin
    using PureIPM, LinearAlgebra, Random, Test

    # StrictMode/TypeContracts are reached through PureIPM's own namespace rather than added to
    # test/Project.toml [deps] ON PURPOSE. Preferences apply only to DIRECT dependencies of the
    # active project (measured): with StrictMode indirect, this env's `[preferences.StrictMode]`
    # block is inert and `checks_enabled()` is false; adding it as a direct dep turns checks on
    # for EVERY dependency, and PureBLAS's own src/verify.jl then fails to precompile
    # (`trmv!` → "allocates / boxes (fast heuristic)", fail_mode = "error"), taking the whole
    # test environment with it. That is an upstream PureBLAS matter, not PureIPM's to patch, so
    # the real checks-on gate lives in benchmark/audit/ instead — see that env's Project.toml.
    SM = PureIPM.StrictMode
    TC = PureIPM.TypeContracts

    # Always non-vacuous: TypeContracts' interface verification and StrictMode's `findings`
    # runtime API both ignore the `checks_enabled` preference (findings takes an explicit mode).
    @test TC.satisfies(PureIPM.Workspace{Float64}, PureIPM.AbstractKKT).satisfied

    rng = MersenneTwister(11)
    m, n = 40, 16
    U = Matrix(qr(randn(rng, m, n)).Q)[:, 1:n]
    V = Matrix(qr(randn(rng, n, n)).Q)
    A = U * Diagonal(exp10.(range(0, -3; length = n))) * V'
    b = randn(rng, m)
    c = 0.1 .* randn(rng, n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    ws = setup(A, b, c, l, u; opts = Options{Float64}(max_iter = 30, force_path = :dense))
    @test solve!(ws) === PureIPM.OPTIMAL      # warm to steady state

    rhs = ones(n)
    x = zeros(n)
    PureIPM.assemble_theta!(ws)
    PureIPM.factorize!(ws)
    PureIPM.kkt_solve!(x, ws, rhs)

    # The guarantee the audit env proves with AllocCheck, measured directly here.
    @test iszero(@allocated solve!(ws))

    @test iszero(@allocated PureIPM.assemble_theta!(ws))
    @test iszero(@allocated PureIPM.factorize!(ws))
    @test iszero(@allocated PureIPM.kkt_solve!(x, ws, rhs))

    # StrictMode's value-free signature-level verdict for the same three ops. TYPE STABILITY only:
    # the `:fast` mode noalloc heuristic reports `kkt_solve!` as "allocates / boxes", which is a
    # false positive — the empirical measurements above are 0 bytes for every one of them, and so
    # is `solve!`, which calls them. Same false-positive class as PureBLAS's own `trmv!`.
    W = typeof(ws)
    for (f, types) in (
            (PureIPM.assemble_theta!, (W,)),
            (PureIPM.factorize!, (W,)),
            (PureIPM.kkt_solve!, (Vector{Float64}, W, Vector{Float64})),
        )
        ts = filter(x -> x.guarantee === :typestable, SM.findings(f, types; mode = :fast))
        @test !isempty(ts)
        @test all(x -> x.status === :pass, ts)
    end

    if SM.checks_enabled()
        # @verify_strict = TypeContracts.@verify (surface + return types) + @strict on each listed
        # call (type-stable + allocation-free). Throws on violation, so reaching @test true is the
        # assertion.
        probe(w) = (PureIPM.assemble_theta!(w); PureIPM.factorize!(w))
        SM.@verify_strict PureIPM.Workspace{Float64} begin
            PureIPM.assemble_theta!(ws)
            probe(ws)
            PureIPM.kkt_solve!(x, ws, rhs)
        end
        SM.@assert_noalloc static = false solve!(ws)   # empirical: see src/verify.jl
        SM.@assert_typestable solve!(ws)
        @test true
    else
        @info "StrictMode checks disabled in this env — @assert_*/@strict half skipped; " *
            "run benchmark/audit/strictmode_audit.jl for the checks-on gate"
        @test_skip false
    end
end
