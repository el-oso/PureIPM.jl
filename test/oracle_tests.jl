# Cross-validation against external QP solvers (Task 10).
#
# PureIPM takes A (m x n) directly; OSQP and HPIPM take a formed Hessian. The equivalence is
#     H = A'A + lambda*I      g = c - A'b        (bounds l, u unchanged)
# per the Options.lambda docstring in src/types.jl. Iterates are NOT compared: these ill-posed
# problems (near-flat directions once regularized) legitimately have different iterates across
# solvers. Only the achieved OBJECTIVE VALUE is compared, on a well-conditioned problem
# (cond(A) ~= 1e2) so all three solvers genuinely converge -- conditioning is bench's job, not
# correctness's.
#
# Both oracles degrade gracefully: if the package fails to load (OSQP_jll missing, or HPIPM's
# vendored libhpipm.so not installed via `julia setup.jl` on this machine/depot), the item
# reports @test_skip instead of failing the suite.

@testsetup module OracleProblem
using LinearAlgebra, Random
export oracle_problem, oracle_obj, relgap

"""Well-conditioned (A cond ~= 1e2) box-QP data, plus the equivalent formed (H, g) oracles use."""
function oracle_problem(; m = 40, n = 100, seed = 1, lambda = 1.0e-6)
    Random.seed!(seed)
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    A = U * Diagonal(exp10.(range(0, 2; length = m))) * V'   # cond(A) ~= 1e2
    b = randn(m)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    H = A' * A + lambda * I
    g = c - A' * b
    return (; A, b, c, l, u, lambda, H, g, m, n)
end

"""½xᵀHx + gᵀx — the objective functional every solver here is (implicitly) minimizing."""
oracle_obj(H, g, x) = 0.5 * dot(x, H * x) + dot(g, x)

relgap(a, b) = abs(a - b) / max(abs(b), 1.0)
end

@testitem "objective agrees with OSQP oracle" setup = [OracleProblem] begin
    using PureIPM, LinearAlgebra

    p = oracle_problem()
    ws = setup(p.A, p.b, p.c, p.l, p.u; opts = Options{Float64}(lambda = p.lambda))
    @test solve!(ws) == PureIPM.OPTIMAL
    ours = oracle_obj(p.H, p.g, ws.x)

    try
        import OSQP
        using SparseArrays
        model = OSQP.Model()
        OSQP.setup!(
            model; P = sparse(p.H), q = p.g, A = sparse(1.0I, p.n, p.n), l = p.l, u = p.u,
            eps_abs = 1.0e-9, eps_rel = 1.0e-9, max_iter = 100_000, verbose = false
        )
        res = OSQP.solve!(model)
        @test res.info.status == :Solved
        theirs = oracle_obj(p.H, p.g, res.x)
        @test relgap(ours, theirs) < 1.0e-6
    catch err
        @warn "OSQP oracle unavailable; skipping" exception = (err, catch_backtrace())
        @test_skip "OSQP unavailable"
    end
end

@testitem "objective agrees with HPIPM oracle" setup = [OracleProblem] begin
    using PureIPM, LinearAlgebra

    p = oracle_problem()
    ws = setup(p.A, p.b, p.c, p.l, p.u; opts = Options{Float64}(lambda = p.lambda))
    @test solve!(ws) == PureIPM.OPTIMAL
    ours = oracle_obj(p.H, p.g, ws.x)

    try
        import HPIPM
        res = HPIPM.solve(p.H, p.g; lb = p.l, ub = p.u)
        @test res.status == :success
        theirs = oracle_obj(p.H, p.g, res.x)
        @test relgap(ours, theirs) < 1.0e-6
    catch err
        @warn "HPIPM oracle unavailable; skipping" exception = (err, catch_backtrace())
        @test_skip "HPIPM unavailable"
    end
end
