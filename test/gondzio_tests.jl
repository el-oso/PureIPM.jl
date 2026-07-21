@testitem "Gondzio correctors keep the Newton equations satisfied" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(5)
    n, m = 40, 60
    A = randn(m, n)
    b = randn(m)
    c = 0.1 .* randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)

    # One Mehrotra predictor+corrector direction at the cold start, on the dense path so the
    # KKT solve is backward stable and the Newton equations can be checked to round-off.
    function mehrotra_direction!(ws)
        PureIPM.initialize!(ws)
        PureIPM.residuals!(ws)
        PureIPM.assemble_theta!(ws)
        @assert PureIPM.factorize!(ws)
        μ = PureIPM.mu(ws)
        ws.ctl .= .-ws.rcl
        ws.ctu .= .-ws.rcu
        PureIPM.build_rhs!(ws, ws.ctl, ws.ctu; dual = true)
        PureIPM.kkt_solve!(ws.dx_a, ws, ws.rhs)
        PureIPM.recover_directions!(ws.dg_a, ws.dt_a, ws.dzl_a, ws.dzu_a, ws, ws.dx_a, ws.ctl, ws.ctu)
        α_a = PureIPM._step_length(ws, ws.dg_a, ws.dt_a, ws.dzl_a, ws.dzu_a, 1.0)
        σ = min(1.0, (PureIPM._mu_affine(ws, α_a) / μ)^3)
        @. ws.ctl = σ * μ - ws.rcl - ws.dg_a * ws.dzl_a
        @. ws.ctu = σ * μ - ws.rcu - ws.dt_a * ws.dzu_a
        PureIPM.build_rhs!(ws, ws.ctl, ws.ctu; dual = true)
        PureIPM.kkt_solve!(ws.dx, ws, ws.rhs)
        PureIPM.recover_directions!(ws.dg, ws.dt, ws.dzl, ws.dzu, ws, ws.dx, ws.ctl, ws.ctu)
        return σ * μ
    end

    # The dual Newton equation `Q dx + λ dx − dzl + dzu = −rd`, which the INCREMENT form must
    # leave untouched (a spurious `−rd` in the corrector right-hand side breaks exactly this).
    function dual_defect(ws)
        y = similar(ws.dx)
        PureIPM.qmul!(y, ws, ws.dx)
        @. y += ws.lambda_prob * ws.dx - ws.dzl + ws.dzu + ws.rd
        return norm(y) / (norm(ws.rd) + 1)
    end

    ws = setup(A, b, c, l, u; opts = Options{Float64}(force_path = :dense, gondzio_correctors = 3))
    σμ = mehrotra_direction!(ws)
    @test dual_defect(ws) < 1.0e-10                  # the uncorrected direction, for reference
    dx0 = copy(ws.dx)
    α0 = PureIPM.step_length(ws)
    α = PureIPM._gondzio!(ws, α0, σμ)

    @test α >= α0
    @test ws.dx != dx0                               # the correctors did real work (non-vacuous)
    @test dual_defect(ws) < 1.0e-10                  # ... and the Newton equations still hold
    @test ws.dg == ws.dx                             # dg = δx accumulated, dt = −δx
    @test ws.dt == -ws.dx
end

@testitem "a non-improving Gondzio corrector is reverted exactly" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(7)
    n, m = 30, 50
    A = randn(m, n)
    ws = setup(
        A, randn(m), 0.1 .* randn(n), fill(-1.0, n), fill(1.0, n);
        opts = Options{Float64}(force_path = :dense, gondzio_correctors = 3)
    )
    PureIPM.initialize!(ws)
    PureIPM.residuals!(ws)
    PureIPM.assemble_theta!(ws)
    @assert PureIPM.factorize!(ws)
    ws.ctl .= .-ws.rcl
    ws.ctu .= .-ws.rcu
    PureIPM.build_rhs!(ws, ws.ctl, ws.ctu; dual = true)
    PureIPM.kkt_solve!(ws.dx, ws, ws.rhs)
    PureIPM.recover_directions!(ws.dg, ws.dt, ws.dzl, ws.dzu, ws, ws.dx, ws.ctl, ws.ctu)
    saved = map(copy, (ws.dx, ws.dg, ws.dt, ws.dzl, ws.dzu))

    # `step_length` is capped at 1, so claiming α₀ = 1 makes EVERY corrector non-improving:
    # the first one must be reverted and the loop must stop.
    @test PureIPM._gondzio!(ws, 1.0, PureIPM.mu(ws)) == 1.0
    @test all(map(==, (ws.dx, ws.dg, ws.dt, ws.dzl, ws.dzu), saved))

    # gondzio_correctors = 0 is a strict no-op: same step length, bit-identical direction.
    ws0 = setup(
        A, randn(m), 0.1 .* randn(n), fill(-1.0, n), fill(1.0, n);
        opts = Options{Float64}(force_path = :dense, gondzio_correctors = 0)
    )
    copyto!(ws0.dx, ws.dx)
    copyto!(ws0.dg, ws.dg)
    copyto!(ws0.dt, ws.dt)
    copyto!(ws0.dzl, ws.dzl)
    copyto!(ws0.dzu, ws.dzu)
    @test PureIPM._gondzio!(ws0, 0.5, 1.0e-3) === 0.5
    @test all(map(==, (ws0.dx, ws0.dg, ws0.dt, ws0.dzl, ws0.dzu), saved))
end

@testitem "correctors reuse the factorization and cut iterations" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(11)
    n, m = 400, 100
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)[:, 1:m]
    A = U * Diagonal(exp10.(range(0, 6; length = m))) * V'
    b = randn(m)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)

    ws0 = setup(A, b, c, l, u; opts = Options{Float64}(gondzio_correctors = 0))
    ws3 = setup(A, b, c, l, u; opts = Options{Float64}(gondzio_correctors = 3))
    @test solve!(ws0) == PureIPM.OPTIMAL
    @test solve!(ws3) == PureIPM.OPTIMAL
    @test ws3.iters < ws0.iters
    # THE POINT: a corrector reuses the CURRENT factorization, so more correctors can only
    # mean FEWER factorizations — never an extra one.
    @test ws3.factorizations <= ws0.factorizations
    # Same answer, judged on the objective: at cond(A) = 1e6 the optimum sits in a flat valley,
    # so `x` itself agrees only to ~1e-3; the objective agrees to 2e-7 relative (measured), which is
    # what a 1e-8 SCALED-residual tolerance buys on an objective of magnitude ~1e12.
    obj(x) = 0.5 * sum(abs2, A * x - b) + dot(c, x)
    @test abs(obj(ws3.x) - obj(ws0.x)) / abs(obj(ws0.x)) < 1.0e-6
end
