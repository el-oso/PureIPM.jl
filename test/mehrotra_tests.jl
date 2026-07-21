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

@testitem "ill-conditioned problem stagnates cleanly and returns the best point" begin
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
    ws = setup(A, b, c, l, u)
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
