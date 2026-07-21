@testitem "diagnostics reports the solve, with active_bounds at the RETURNED point" begin
    using PureIPM, LinearAlgebra, Random

    # bounds BIND: Q = 2I, c = -2 → unconstrained optimum x = 1, clipped to u = 0.5
    n = 5
    ws = setup(Matrix(sqrt(2.0)I, n, n), zeros(n), fill(-2.0, n), fill(-10.0, n), fill(0.5, n))
    @test solve!(ws) == PureIPM.OPTIMAL
    d = diagnostics(ws)
    @test d.n == n && d.m == n
    @test d.status == PureIPM.OPTIMAL
    @test d.iters > 0 && d.factorizations > 0
    @test d.elapsed_ms > 0
    @test d.path_initial === :dense && d.path_final === :dense
    @test !d.path_switched
    @test d.active_bounds == n                         # all 5 upper bounds active

    # bounds do NOT bind: interior optimum, wide box
    Random.seed!(5)
    m, k = 30, 60
    A = randn(m, k)
    wsi = setup(A, randn(m), zeros(k), fill(-1.0e3, k), fill(1.0e3, k))
    @test solve!(wsi) == PureIPM.OPTIMAL
    @test diagnostics(wsi).active_bounds == 0
end

@testitem "diagnostics_json emits every key as a JSON scalar" begin
    using PureIPM, LinearAlgebra
    n = 5
    ws = setup(Matrix(sqrt(2.0)I, n, n), zeros(n), fill(-2.0, n), fill(-10.0, n), fill(0.5, n))
    solve!(ws)
    s = diagnostics_json(ws)
    @test startswith(s, "{") && endswith(s, "}")
    for k in keys(diagnostics(ws))
        @test occursin("\"$k\":", s)
    end
    @test occursin("\"status\":\"OPTIMAL\"", s)
    @test occursin("\"path_final\":\"dense\"", s)
    @test occursin("\"active_bounds\":5", s)
    @test occursin("\"path_switched\":false", s)
    @test count(==(','), s) == length(diagnostics(ws)) - 1   # no stray separators
end
