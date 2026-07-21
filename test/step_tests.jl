@testitem "max_step is the largest alpha keeping v nonnegative" begin
    using PureIPM
    @test PureIPM.max_step([1.0, 2.0, 3.0], [-0.5, -1.0, 1.0]) ≈ 2.0
    @test PureIPM.max_step([1.0, 2.0], [0.5, 1.0]) == Inf
    @test PureIPM.max_step([1.0, 2.0], [0.0, 0.0]) == Inf
end

@testitem "recover_directions! matches the Newton relations" begin
    using PureIPM, LinearAlgebra
    n = 6
    ws = setup(randn(4, n), zeros(4), randn(n), fill(-1.0, n), fill(1.0, n))
    PureIPM.initialize!(ws)
    d = randn(n)
    ctl = randn(n)
    ctu = randn(n)
    PureIPM.recover_directions!(ws.dg, ws.dt, ws.dzl, ws.dzu, ws, d, ctl, ctu)
    @test ws.dg ≈ d
    @test ws.dt ≈ -d
    @test ws.dzl ≈ (ctl .- ws.zl .* ws.dg) ./ ws.g
    @test ws.dzu ≈ (ctu .- ws.zu .* ws.dt) ./ ws.t
end

@testitem "take_step! keeps the iterate strictly interior" begin
    using PureIPM, LinearAlgebra
    n = 8
    ws = setup(randn(3, n), zeros(3), randn(n), fill(-1.0, n), fill(1.0, n))
    PureIPM.initialize!(ws)
    ws.dx .= randn(n) .* 10
    PureIPM.recover_directions!(ws.dg, ws.dt, ws.dzl, ws.dzu, ws, ws.dx, randn(n), randn(n))
    α = PureIPM.step_length(ws)
    @test 0 < α <= 1
    PureIPM.take_step!(ws, α)
    @test all(ws.g .> 0) && all(ws.t .> 0)
    @test all(ws.zl .> 0) && all(ws.zu .> 0)
    @test ws.g ≈ ws.x .- ws.p.l
    @test ws.t ≈ ws.p.u .- ws.x
end
