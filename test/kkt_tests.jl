@testitem "woodbury and dense paths agree to 1e-10" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(4)
    n = 80
    m = 20
    A = randn(m, n)
    z = zeros(n)
    zb = zeros(m)
    p = (zb, z, fill(-1.0, n), fill(1.0, n))
    w1 = setup(A, p...; opts = Options{Float64}(force_path = :woodbury))
    w2 = setup(A, p...; opts = Options{Float64}(force_path = :dense))
    th = 1.0 .+ rand(n)
    w1.theta .= th
    w2.theta .= th
    @test PureIPM.factorize!(w1)
    @test PureIPM.factorize!(w2)
    @test isone(w1.factorizations)
    @test isone(w2.factorizations)
    rhs = randn(n)
    x1 = zeros(n)
    x2 = zeros(n)
    PureIPM.kkt_solve!(x1, w1, rhs)
    PureIPM.kkt_solve!(x2, w2, rhs)
    @test norm(x1 - x2) / norm(x2) < 1.0e-10
    # and both actually solve (Q + Θ) x = rhs
    K = A' * A + Diagonal(th)
    @test norm(K * x1 - rhs) / norm(rhs) < 1.0e-10
    @test norm(K * x2 - rhs) / norm(rhs) < 1.0e-10
end

@testitem "factorize! returns false on a non-positive-definite dense system" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(7)
    n = 20
    m = 5
    A = randn(m, n)
    z = zeros(n)
    zb = zeros(m)
    ws = setup(
        A, zb, z, fill(-1.0, n), fill(1.0, n);
        opts = Options{Float64}(force_path = :dense)
    )
    ws.theta .= -1.0e6                     # drives Q + Θ indefinite
    @test !PureIPM.factorize!(ws)
    @test iszero(ws.factorizations)
end

@testitem "assemble_theta! computes zl/g + zu/t" begin
    using PureIPM, LinearAlgebra
    n = 6
    A = randn(3, n)
    z = zeros(n)
    ws = setup(
        A, zeros(3), z, fill(-1.0, n), fill(1.0, n);
        opts = Options{Float64}(lambda = 1.0e-6)   # PINNED: lambda defaults to 0 (see Options)
    )
    ws.zl .= 2.0
    ws.zu .= 6.0
    ws.g .= 4.0
    ws.t .= 3.0
    PureIPM.assemble_theta!(ws)
    @test all(ws.theta .≈ 2.5 + 1.0e-6)               # zl/g + zu/t + the pinned lambda
end

@testitem "a hybrid workspace defers Q = AᵀA to the first switch" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(42)
    m, n = 60, 240
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    A = U * Diagonal(exp10.(range(0, 6; length = m))) * V'   # cond(A) = 1e6 — forces a switch
    b = randn(m)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)

    # The dense buffers (2 n×n, ~10 MB at n = 800) and the syrk! forming Q (~2.4 ms at
    # m = 200, n = 800) are not paid at setup...
    ws = setup(A, b, c, l, u)
    @test ws.hybrid
    @test size(ws.Q) == (0, 0) && size(ws.W) == (0, 0)
    @test solve!(ws) == PureIPM.OPTIMAL
    @test ws.path_switched
    @test size(ws.Q) == (n, n) && size(ws.W) == (n, n)      # ... but they are there once needed

    # ... and forming them at setup instead (the OLD eager behaviour) changes nothing: the
    # answer is bit-identical.
    we = setup(A, b, c, l, u)
    PureIPM._ensure_dense!(we)
    @test size(we.Q) == (n, n)
    @test solve!(we) == PureIPM.OPTIMAL
    @test we.x == ws.x
    @test we.iters == ws.iters && we.factorizations == ws.factorizations

    # A well-conditioned problem never switches, and never forms Q at all.
    wn = setup(randn(m, n), randn(m), randn(n), l, u)
    @test wn.hybrid
    @test solve!(wn) == PureIPM.OPTIMAL
    @test !wn.path_switched
    @test size(wn.Q) == (0, 0) && size(wn.W) == (0, 0)
end
