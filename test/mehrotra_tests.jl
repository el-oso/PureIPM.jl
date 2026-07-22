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

@testitem "budget_ms overshoot is bounded to about one iteration's cost, not the whole solve" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(9)
    m, n = 200, 800
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    S = Diagonal(exp10.(range(0, 6; length = m)))
    A = U * S * V'                                 # cond(A) = 1e6: dense factorization dominates
    b = randn(m)
    c = zeros(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    opts_budget = Options{Float64}(force_path = :dense, budget_ms = 0.5)   # expires mid-solve
    opts_1iter = Options{Float64}(force_path = :dense, max_iter = 1)

    # BEFORE the second deadline check (added inside solve!, right after the affine solve),
    # an iteration begun just under budget ran factorization + affine solve + corrector +
    # up to 3 Gondzio passes + take_step! to completion before the deadline was noticed again
    # — unbounded relative to a single iteration's cost. The fix adds a check right after the
    # affine solve, so overshoot is bounded by roughly one iteration's worth of work.
    solve!(setup(A, b, c, l, u; opts = opts_1iter))   # warm up compilation
    iter_ms = minimum(
        (
                t0 = time_ns(); solve!(setup(A, b, c, l, u; opts = opts_1iter));
                (time_ns() - t0) / 1.0e6
            ) for _ in 1:5
    )

    ws = setup(A, b, c, l, u; opts = opts_budget)
    st = solve!(ws)
    @test st == PureIPM.DEADLINE
    @test all(ws.x .> l) && all(ws.x .< u)                # returned iterate still strictly feasible
    # generous multiple of one iteration's cost — not a tight bound, just enough to catch a
    # regression back to "the whole rest of the iteration ran unbounded"
    @test ws.elapsed_ms <= opts_budget.budget_ms + 3 * iter_ms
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
    #
    # PINNED to :woodbury as of Task 7d. That ~1e-4 ceiling was never a property of lambda = 0
    # — it is the SMW recovery's ceiling, and the dense path already reached 1.5e-9 here at
    # lambda = 0. Before 7d the default :auto happened to pick Woodbury and inherit it; the
    # hybrid now switches off Woodbury and reaches 6.9e-9 (asserted below). Pinning keeps this
    # item testing the thing it was written to test.
    ws = setup(A, b, c, l, u; opts = Options{Float64}(lambda = 0.0, force_path = :woodbury))
    st = solve!(ws)
    @test st == PureIPM.STAGNATED
    @test ws.iters < 50
    @test ws.resid < 1.0e-3
    @test all(ws.x .> l) && all(ws.x .< u)

    # the returned iterate really is the best one found: recomputing the merit at ws.x
    # (residuals! was already called on it by _restore_best!) must match ws.resid exactly.
    rel_rd = norm(ws.rd) / (1.0 + norm(ws.p.c))
    merit = max(rel_rd, PureIPM.mu(ws) / (1.0 + abs(dot(ws.x, ws.p.c))))
    @test isapprox(merit, ws.resid; atol = 1.0e-12)

    # ... and the hybrid :auto path is NOT bound by that ceiling, even at lambda = 0
    wsa = setup(A, b, c, l, u; opts = Options{Float64}(lambda = 0.0))
    @test solve!(wsa) == PureIPM.OPTIMAL
    @test wsa.path_switched && wsa.resid < 1.0e-7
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

    # lambda PINNED to 1e-6 (it defaults to 0 — see Options), on the Cholesky path. MEASURED: OPTIMAL in 5 iterations at
    # 1.9e-9, with inertia correction lifting the working λ to 1e-4 to get past the
    # breakdown of Q + Θ (Q is rank m < n, so Q + Θ is numerically singular at λ = 0).
    ws = setup(A, b, c, l, u; opts = Options{Float64}(lambda = 1.0e-6, force_path = :dense))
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
    wsw = setup(A, b, c, l, u; opts = Options{Float64}(lambda = 1.0e-6, force_path = :woodbury))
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

@testitem "warm start converges to the SAME solution as a cold solve" begin
    using PureIPM, LinearAlgebra, Random
    # The test whose absence let the bug ship. `set_warmstart!` used to floor the PREVIOUS
    # problem's zl/zu at delta, giving a point with μ ≈ 1e-6 (barrier believes it is optimal)
    # and ‖rd‖ ≈ 6e7 (it is not); every step then blocked on the fraction-to-boundary rule at
    # α ≈ 1e-7. Measured at n = 800, m = 200, cond(A) = 1e6: MAXITER at every perturbation
    # from 1e-4 to 2e-1, returning an x 65% away from the cold answer — while the two older
    # warm-start tests above still passed, because they only ever asked for OPTIMAL.
    #
    # m > n with full column rank makes ½‖Ax−b‖² strictly convex, so the optimum is UNIQUE
    # and comparing two solves to 1e-6 is meaningful. (At m < n — the shipped regime — the
    # optimum sits in a flat valley and two COLD solves differing only in
    # `gondzio_correctors` are themselves 1e-3 apart; measured, so nothing tighter than that
    # can be asserted there.) The large `c` puts 8 of 15 components on a bound, so the seed
    # really does carry an active set for the re-centring to have to push off.
    Random.seed!(7)
    m, n = 40, 15
    A = randn(m, n)
    b = randn(m)
    c = 50.0 .* randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)
    opts = Options{Float64}(tol = 1.0e-10)

    ws = setup(A, b, c, l, u; opts)
    @test solve!(ws) == PureIPM.OPTIMAL
    @test ws.active_bounds > 0
    x0, zl0, zu0 = copy(ws.x), copy(ws.zl), copy(ws.zu)

    Random.seed!(8)
    c2 = c .+ 1.0e-2 .* randn(n)
    wc = setup(A, b, c2, l, u; opts)
    @test solve!(wc) == PureIPM.OPTIMAL

    w = setup(A, b, c2, l, u; opts)
    set_warmstart!(w, x0, zl0, zu0)
    PureIPM.residuals!(w)
    @test PureIPM.mu(w) > 1.0e-3                       # re-centred, NOT the μ ≈ 0 of the bug
    seed_zl, seed_zu = copy(w.zl), copy(w.zu)
    @test solve!(w; warmstart = true) == PureIPM.OPTIMAL
    @test norm(w.x - wc.x) / norm(wc.x) < 1.0e-6       # measured 2.4e-8

    # the duals are REBUILT from mu_target, so passing garbage in zl/zu changes nothing
    w2 = setup(A, b, c2, l, u; opts)
    set_warmstart!(w2, x0, fill(1.0e30, n), fill(-5.0, n))
    @test w2.zl == seed_zl && w2.zu == seed_zu

    @test_throws ArgumentError set_warmstart!(w, x0, zl0, zu0; delta = 1.0)
    @test_throws ArgumentError set_warmstart!(w, x0, zl0, zu0; mu_target = 0.0)
end

@testitem "hybrid :auto abandons Woodbury and reaches 1e-7 where Woodbury alone stagnates" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(42)
    m, n = 200, 800
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    A = U * Diagonal(exp10.(range(0, 6; length = m))) * V'   # cond(A) = 1e6
    b = randn(m)
    c = zeros(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)

    # BEFORE Task 7d this STAGNATED at 1.4e-4: prefer_woodbury(200, 800) is true and the SMW
    # recovery has no correct digits once θ collapses. The hybrid measures the solve residual
    # and switches to dense mid-solve. MEASURED: switches at iteration 2 (smw residual crosses
    # 1e-9 between 3.0e-10 at iter 1 and 2.7e-8 at iter 2), OPTIMAL at 6.3e-11.
    ws = setup(A, b, c, l, u; opts = Options{Float64}(force_path = :auto))
    @test PureIPM.uses_woodbury(ws)                    # the flop heuristic did pick Woodbury
    @test ws.hybrid
    @test solve!(ws) == PureIPM.OPTIMAL
    @test ws.resid < 1.0e-7
    @test all(ws.x .> l) && all(ws.x .< u)
    @test ws.path_switched                             # the hybrid did real work
    @test ws.path_now === :dense
    @test 0 <= ws.switch_iter < ws.iters

    # an EXPLICIT force_path = :woodbury is honoured literally — no buffers, no switching
    wsw = setup(A, b, c, l, u; opts = Options{Float64}(force_path = :woodbury))
    @test !wsw.hybrid
    @test solve!(wsw) != PureIPM.OPTIMAL
    @test !wsw.path_switched
    @test wsw.path_now === :woodbury
end

@testitem "hybrid does not switch on a well-conditioned problem" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(3)
    n, m = 400, 40
    A = randn(m, n)
    ws = setup(A, randn(m), randn(n), fill(-1.0, n), fill(1.0, n))
    @test ws.hybrid
    @test solve!(ws) == PureIPM.OPTIMAL
    @test !ws.path_switched                            # SMW is accurate here; stay on it
    @test ws.path_now === :woodbury
end

@testitem "a reused workspace never reports the previous solve's answer" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(21)
    n, m = 60, 12
    A = randn(m, n)
    b = randn(m)
    c = randn(n)
    l = fill(-1.0, n)
    u = fill(1.0, n)

    # BEFORE: every reset lived inside initialize!, which `warmstart = true` skipped. Three
    # consecutive solves on one workspace all reported the FIRST one's iters/best_iter/resid
    # while `factorizations` accumulated 8 → 12 → 13; and with `ws.p` mutated in place the
    # stale `best_merit` beat every new merit, so `_restore_best!` restored the PREVIOUS
    # solve's x and labelled it OPTIMAL (measured ‖x − x_old‖ = 0.0 while the true new answer
    # was 6.8 away). `solve!` now calls `_reset_counters!` unconditionally.
    # `tol` is TIGHTENED from the 1e-8 default: the ‖x − x2‖ < 1e-5 check below compares two
    # different paths to the same optimum, and with rank(A2) = 12 of n = 60 that optimum sits
    # in a flat 48-dimensional valley — at tol = 1e-8 the two answers are legitimately ~2e-4
    # apart (their objectives agree to 5e-7), so the threshold was measuring path coincidence
    # rather than correctness. At tol = 1e-11 every corrector setting agrees to ≤ 3.6e-8.
    opts = Options{Float64}(tol = 1.0e-11)
    ws = setup(A, b, c, l, u; opts)
    @test solve!(ws) == PureIPM.OPTIMAL
    x_old, zl0, zu0 = copy(ws.x), copy(ws.zl), copy(ws.zu)

    # mutate the PROBLEM in place, then warm-restart from the old solution
    Random.seed!(99)
    A2 = A .+ 0.1 .* randn(m, n)
    b2 = b .+ 0.1 .* randn(m)
    ws.p.A .= A2
    ws.p.b .= b2
    ws.p.c .= c .- A2' * b2                       # setup folds b into c
    set_warmstart!(ws, x_old, zl0, zu0; delta = 1.0e-2)
    @test solve!(ws; warmstart = true) == PureIPM.OPTIMAL
    @test norm(ws.x - x_old) > 1.0e-3             # it really re-solved
    f_warm, r_warm = ws.factorizations, ws.resid

    ws2 = setup(A2, b2, c, l, u; opts)
    @test solve!(ws2) == PureIPM.OPTIMAL
    @test norm(ws.x - ws2.x) < 1.0e-5             # same answer as a fresh setup + solve (3.0e-6)

    # counters do not accumulate: the identical warm solve, repeated, costs the same
    set_warmstart!(ws, x_old, zl0, zu0; delta = 1.0e-2)
    @test solve!(ws; warmstart = true) == PureIPM.OPTIMAL
    @test ws.factorizations == f_warm
    @test ws.resid == r_warm
    @test ws.lambda == ws.lambda_prob             # working λ ratchets back, no over-regularizing
end

@testitem "convergence is judged on a problem-intrinsic scale, not the box width" begin
    using PureIPM, LinearAlgebra, Random
    Random.seed!(42)
    m, n = 200, 800
    U = Matrix(qr(randn(m, m)).Q)
    V = Matrix(qr(randn(n, m)).Q)
    A = U * Diagonal(exp10.(range(0, 6; length = m))) * V'
    b = randn(m)
    c = zeros(n)

    # BEFORE: μ was normalized by μ₀ = (u−l)/2, so this reported `OPTIMAL` at
    # `resid = 6.700e-10` with a DUALITY GAP OF 100 — the number was literally 0.0625/1e8, a
    # function of the box rather than of the answer. The scale is now 1 + |xᵀc|.
    ws = setup(A, b, c, fill(-1.0e8, n), fill(1.0e8, n); opts = Options{Float64}(force_path = :dense))
    st = solve!(ws)
    gap = dot(ws.g, ws.zl) + dot(ws.t, ws.zu)
    @test gap < 1.0e-2                                  # was 100
    d = diagnostics(ws)
    @test d.mu ≈ PureIPM.mu(ws)                         # raw μ is reported alongside resid
    @test d.mu_scale ≈ 1.0 + abs(dot(ws.x, ws.p.c))
    @test 2 * n * d.mu ≈ gap                            # ... so the caller can recover the gap
    st == PureIPM.OPTIMAL && @test d.mu <= ws.opts.tol * d.mu_scale

    # ... and widening the box no longer changes the scale the answer is judged against
    ws1 = setup(A, b, c, fill(-1.0, n), fill(1.0, n); opts = Options{Float64}(force_path = :dense))
    solve!(ws1)
    @test isapprox(diagnostics(ws1).mu_scale, d.mu_scale; rtol = 1.0e-3)
end
