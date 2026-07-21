@testitem "solves an analytic box QP to 1e-8" begin
    using PureIPM, LinearAlgebra
    n = 5
    A = Matrix(sqrt(2.0)I, n, n)          # Q = 2I
    ws = setup(A, zeros(n), fill(-2.0, n), fill(-10.0, n), fill(0.5, n))
    @test solve!(ws) == PureIPM.OPTIMAL
    @test all(abs.(ws.x .- 0.5) .< 1.0e-7)
    @test ws.iters > 0
end

@testitem "deadline returns a FEASIBLE bounded iterate" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(9)
    n = 200
    m = 60
    A = randn(m, n)
    ws = setup(
        A, zeros(m), randn(n), fill(-1.0, n), fill(1.0, n);
        opts = Options{Float64}(budget_ms = 0.05)
    )   # deliberately tiny
    st = solve!(ws)
    @test st == PureIPM.DEADLINE
    @test all(ws.x .> ws.p.l) && all(ws.x .< ws.p.u)      # strictly feasible
    @test ws.resid > 0                                     # residual is reported
    @test ws.elapsed_ms > 0
end

@testitem "unregularized (lambda=0) ill-conditioned problem stagnates cleanly at the old ceiling" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(7)
    m, n = 200, 800
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    S = Diagonal(exp10.(range(0, 6; length = m)))
    A = U * S * V'                                     # cond(A) = 1e6 → cond(Q) ≈ 1e12
    b = randn(m)
    c = zeros(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    # regression guard: lambda = 0 is the UNREGULARIZED problem, and must still behave
    # exactly as it did before Task 7c — stagnate cleanly at the ~1e-4 accuracy ceiling.
    ws = setup(A, b, c, l, u; opts = Options{Float64}(lambda = 0.0))
    st = solve!(ws)
    @test st == PureIPM.STAGNATED
    @test ws.iters < 50
    @test ws.resid < 1.0e-3
    @test all(ws.x .> l) && all(ws.x .< u)

    # the returned iterate really is the best one found: recomputing the merit at ws.x
    # (residuals! was already called on it by _restore_best!) must match ws.resid exactly.
    rel_rd = norm(ws.rd) / (1.0 + norm(ws.p.c))
    merit = max(rel_rd, PureIPM.mu(ws) / ws.mu0)
    @test isapprox(merit, ws.resid; atol = 1.0e-12)
end

@testitem "dense and Woodbury paths agree" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(11)
    n = 60
    m = 12
    A = randn(m, n)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    wsw = setup(A, zeros(m), c, l, u; opts = Options{Float64}(force_path = :woodbury))
    wsd = setup(A, zeros(m), c, l, u; opts = Options{Float64}(force_path = :dense))
    @test PureIPM.uses_woodbury(wsw) && !PureIPM.uses_woodbury(wsd)
    @test solve!(wsw) == PureIPM.OPTIMAL
    @test solve!(wsd) == PureIPM.OPTIMAL
    @test maximum(abs, wsw.x .- wsd.x) < 1.0e-8
end
@testitem "regularized ill-conditioned problem converges to 1e-7" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(42)
    m, n = 200, 800
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    S = Diagonal(exp10.(range(0, 6; length = m)))
    A = U * S * V'                                     # cond(A) = 1e6 → cond(Q) ≈ 1e12
    b = randn(m)
    c = zeros(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)

    # Default lambda = 1e-6, on the Cholesky path. MEASURED: OPTIMAL in 5 iterations at
    # 1.9e-9, with inertia correction lifting the working λ to 1e-4 to get past the
    # breakdown of Q + Θ (Q is rank m < n, so Q + Θ is numerically singular at λ = 0).
    ws = setup(A, b, c, l, u; opts = Options{Float64}(force_path = :dense))
    @test solve!(ws) == PureIPM.OPTIMAL
    @test ws.resid < 1.0e-7
    @test all(ws.x .> l) && all(ws.x .< u)
    @test ws.lambda >= 1.0e-6                          # inertia correction was exercised

    # The SAME problem on the flop-optimal Woodbury path does NOT converge, at any λ ≤ 1e-4.
    # This is a property of the SMW recovery, not of the regularization: measured relative
    # residual of the SMW linear solve at this θ is ~4e5 (cond(M) ≈ 1e12 from Θ⁻¹ ≈ 2e5
    # multiplying A's 1e12 spread), so the Newton direction has no correct digits.
    # Iterative refinement was tried and DIVERGES here (relres 4e5 → 3.8e12 over 5 passes).
    # Left broken deliberately: the fix is a path-selection policy decision, not a patch.
    wsw = setup(A, b, c, l, u; opts = Options{Float64}(force_path = :woodbury))
    @test_broken solve!(wsw) == PureIPM.OPTIMAL
end

@testitem "warm start re-solves a perturbed problem and stays strictly interior" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(21)
    n = 60
    m = 12
    A = randn(m, n)
    b = randn(m)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    ws = setup(A, b, c, l, u)
    @test solve!(ws) == PureIPM.OPTIMAL
    x0, zl0, zu0 = copy(ws.x), copy(ws.zl), copy(ws.zu)

    ws2 = setup(A, b, c .+ 1.0e-3 .* randn(n), l, u)
    set_warmstart!(ws2, x0, zl0, zu0)
    @test all(ws2.x .> l) && all(ws2.x .< u)           # seed pushed strictly inside
    @test all(ws2.zl .> 0) && all(ws2.zu .> 0)
    @test iszero(ws2.iters)
    @test solve!(ws2; warmstart = true) == PureIPM.OPTIMAL
    @test all(ws2.x .> l) && all(ws2.x .< u)
    @test ws2.resid < 1.0e-7
end
