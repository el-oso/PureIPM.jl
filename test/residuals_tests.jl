@testitem "qmul! agrees with AᵀA on both paths" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(4)
    n = 40
    m = 12
    A = randn(m, n)                        # m ≪ n → woodbury
    z = zeros(n)
    zb = zeros(m)
    p = (zb, z, fill(-1.0, n), fill(1.0, n))
    wW = setup(A, p...; opts = Options{Float64}(force_path = :woodbury))
    wD = setup(A, p...; opts = Options{Float64}(force_path = :dense))
    @test PureIPM.uses_woodbury(wW)
    @test !PureIPM.uses_woodbury(wD)
    x = randn(n)
    ref = A' * (A * x)
    yW = zeros(n)
    yD = zeros(n)
    PureIPM.qmul!(yW, wW, x)
    PureIPM.qmul!(yD, wD, x)
    @test norm(yW - ref) / norm(ref) < 1.0e-12
    @test norm(yD - ref) / norm(ref) < 1.0e-12
end

@testitem "residuals vanish at an analytic optimum and μ is judged against 1+|xᵀc|" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(5)
    n = 12
    m = 30
    A = randn(m, n)
    b = randn(m)
    c = zeros(n)
    xstar = A \ b                          # ½‖Ax−b‖² minimizer, strictly interior below
    l = xstar .- 1.0
    u = xstar .+ 1.0
    ws = setup(A, b, c, l, u; opts = Options{Float64}(lambda = 0.0))   # unregularized KKT identity
    ws.x .= xstar
    ws.zl .= 0.0
    ws.zu .= 0.0
    ws.g .= ws.x .- l
    ws.t .= u .- ws.x
    PureIPM.residuals!(ws)
    @test norm(ws.rd) < 1.0e-9
    @test iszero(PureIPM.mu(ws))

    # μ = mean complementarity over the 2n bound pairs
    ws.zl .= 2.0
    ws.zu .= 4.0
    ws.g .= 1.0
    ws.t .= 1.0
    PureIPM.residuals!(ws)
    @test PureIPM.mu(ws) ≈ 3.0
    @test all(ws.rcl .≈ 2.0)
    @test all(ws.rcu .≈ 4.0)

    # BEFORE: μ was normalized by μ₀ = (u−l)/2, so a wide box bought accuracy the solver
    # never achieved (measured: OPTIMAL at resid 6.7e-10 with a duality gap of 100 on a
    # ±1e8 box). The scale is now problem-intrinsic: 1 + |xᵀc|.
    scale = 1.0 + abs(dot(ws.x, ws.p.c))
    @test PureIPM._mu_scale(ws) ≈ scale
    ws.rcl .= 0.4e-8 * scale
    ws.rcu .= 0.4e-8 * scale               # μ = 0.4e-8·scale ≤ tol·scale
    @test !PureIPM.converged(ws)           # ... but rd is still large
    ws.rd .= 0.0
    @test PureIPM.converged(ws)
    ws.rcl .= 2.0e-8 * scale
    ws.rcu .= 2.0e-8 * scale               # μ = 2e-8·scale > tol·scale
    @test !PureIPM.converged(ws)
end
