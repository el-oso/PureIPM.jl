@testitem "setup dispatches on m and is inferred" begin
    using PureIPM, LinearAlgebra, Test
    n = 60
    A_small = randn(10, n)      # m << n  -> Woodbury
    A_big = randn(80, n)      # m^2 n + m^3/3 > n^3/3 -> dense
    # ponytail: b lives in the residual space (‖Ax−b‖²), so its length is m, not n — the
    # brief's Step-1 test shared one (zeros(n), zeros(n), l, u) tuple across both calls,
    # which cannot satisfy PureBLAS.gemv!(tmp, A, b; trans='T')'s length(b)==size(A,1)
    # check for either m (10 or 80); c, l, u are correctly n-length (they live in x-space).
    c = zeros(n); l = fill(-1.0, n); u = fill(1.0, n)
    ws1 = @inferred setup(A_small, zeros(size(A_small, 1)), c, l, u)
    ws2 = @inferred setup(A_big, zeros(size(A_big, 1)), c, l, u)
    @test PureIPM.uses_woodbury(ws1)
    @test !PureIPM.uses_woodbury(ws2)
    for nm in fieldnames(typeof(ws1))
        @test isconcretetype(fieldtype(typeof(ws1), nm))
    end
end

@testitem "setup rejects infinite bounds" begin
    using PureIPM
    n = 4; A = randn(3, n)
    @test_throws ArgumentError setup(A, zeros(n), zeros(n), [-Inf, -1, -1, -1.0], fill(1.0, n))
end
