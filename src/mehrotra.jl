"""
    _reset_counters!(ws)

Everything `solve!` must forget about the PREVIOUS solve — counters, status, the
best-iterate record, the path decision, and the working Tikhonov weight. Called
unconditionally at `solve!` entry (including `warmstart = true`), so a reused workspace can
never report a stale answer.

`ws.lambda` must ratchet back to `ws.lambda_prob`: one inertia correction otherwise
over-regularizes every later warm solve. `ws.resid` starts at `NaN`, not `0`, so a solve that
never records an iterate is distinguishable from a perfect one.
"""
function _reset_counters!(ws::Workspace{T}) where {T}
    ws.iters = 0
    ws.factorizations = 0
    ws.active_bounds = 0
    ws.resid = T(NaN)
    ws.mu_final = T(NaN)
    ws.mu_scale = T(NaN)
    ws.elapsed_ms = zero(T)
    ws.status = MAXITER
    ws.best_merit = typemax(T)
    ws.best_iter = 0
    ws.lambda = ws.lambda_prob
    ws.path_now = ws.woodbury ? :woodbury : :dense
    ws.path_switched = false
    ws.switch_iter = -1
    ws.smw_resid = zero(T)
    return nothing
end

"""Cold start: `x` at the box midpoint, `zl = zu = 1`, counters cleared."""
function initialize!(ws::Workspace{T}) where {T}
    l, u = ws.p.l, ws.p.u
    @inbounds @simd for i in eachindex(ws.x)
        ws.x[i] = (l[i] + u[i]) / 2
        ws.g[i] = ws.x[i] - l[i]
        ws.t[i] = u[i] - ws.x[i]
        ws.zl[i] = one(T)
        ws.zu[i] = one(T)
    end
    _reset_counters!(ws)
    return nothing
end

"""
`μ` a COLD start would produce: `initialize!` puts `x` at the box midpoint with `zl = zu = 1`,
so `μ₀ = mean((u−l)/2)`. Used to make `set_warmstart!`'s `mu_target` unit-invariant — a
target expressed as a fraction of `μ₀_cold` means the same thing however the box is scaled.
"""
function _mu_cold(ws::Workspace{T}) where {T}
    s = zero(T)
    @inbounds @simd for i in eachindex(ws.p.l)
        s += (ws.p.u[i] - ws.p.l[i]) / 2
    end
    return s / ws.p.n
end

"""
    set_warmstart!(ws, x, zl, zu; delta = 0.1, mu_target = 0.1 * μ₀_cold) -> ws

Seed the iterate from a previous solution and RE-CENTRE it: `x` is pushed strictly inside the
box, no closer to either bound than `delta * (u−l)/2`, and the multipliers are rebuilt from
scratch at the target barrier parameter, `zl = mu_target/g`, `zu = mu_target/t`. Counters are
reset. Pass `warmstart = true` to `solve!` to use it.

`delta` is a FRACTION of the box half-width, not an absolute distance — an absolute push is
meaningless on a box of ±1e4 and is what makes the whole thing fall over (see below).

**`zl`/`zu` are IGNORED** — they are kept in the signature for API compatibility only. The
previous problem's multipliers are exactly the information that must be discarded: they
belong to a different `rd = Qx + λx + c − zl + zu`. Before this was fixed, `set_warmstart!`
floored the old `zl`/`zu` at `delta`, which gave a point with `μ ≈ 1e-6` (the barrier method
believes it is optimal) and `‖rd‖ ≈ 6e7` (it is not). Measured at n = 800, m = 200,
cond(A) = 1e6: every four blocks sat on their `1e-6` floors, the fraction-to-boundary rule
capped every step at `α ≈ 1e-7`, `‖rd‖` never moved, and the solve hit MAXITER at 50 for
every perturbation from 1e-4 to 2e-1 — returning an answer 65% away from the cold solution.

`mu_target` is the standard Gondzio-style fix: a well-centred point at moderate μ, which is
the prerequisite for a barrier method to make progress. It defaults to `0.1 · μ₀_cold`
(`_mu_cold`), so it too is invariant to how the box is scaled.

**Both defaults were picked by sweep, and the sweep has no interior optimum** — see
`bench/warm_loop.jl`. On the problem above, iterations fall MONOTONICALLY as `delta` grows,
and `delta → 1` with `mu_target → μ₀_cold` IS the cold start, which is the best member of the
family (9/9/10 iterations at perturbation 1e-4/1e-2/2e-1). Measured, `delta`/`mu_target`:

    1e-6 / any     50 / 50 / 50   MAXITER  — the old push; μ alone cannot rescue it
    1e-2 / 1e-1    16 / 22 / 23   OPTIMAL
    1e-1 / 1e-1    12 / 13 / 13   OPTIMAL  ← default
    3e-1 / 1e-1     9 / 12 / 11   OPTIMAL
    9e-1 / 1e+0     9 / 11 / 10   OPTIMAL  — indistinguishable from a cold start

The default is therefore chosen for CONVERGENCE ROBUSTNESS (OPTIMAL at every perturbation
tested, while retaining as much of the seed as that allows), not for a speed win — there is
no measured speed win to be had.

HONESTLY, EVEN FIXED: warm-starting an interior-point method buys nothing here. Re-centring
is what makes it CONVERGE, but re-centring also throws μ back to a moderate value, so the
barrier has to be re-walked either way, and the seed's active set — precisely the components
the push has to destroy — is where all the information was. Warm start now converges to the
cold answer, but costs MORE iterations than a cold start at every perturbation measured. It
is a correct option, not a recommended one.
"""
function set_warmstart!(
        ws::Workspace{T}, x::Vector{T}, zl::Vector{T}, zu::Vector{T};
        delta::T = T(0.1), mu_target::T = T(0.1) * _mu_cold(ws)
    ) where {T}
    zero(T) < delta < one(T) ||
        throw(ArgumentError("delta is a fraction of the box half-width; need 0 < delta < 1"))
    mu_target > zero(T) || throw(ArgumentError("mu_target must be positive"))
    l, u = ws.p.l, ws.p.u
    @inbounds for i in eachindex(ws.x)
        d = delta * (u[i] - l[i]) / 2      # relative push: `lo < hi` for any delta < 1
        ws.x[i] = clamp(x[i], l[i] + d, u[i] - d)
        ws.g[i] = ws.x[i] - l[i]
        ws.t[i] = u[i] - ws.x[i]
        ws.zl[i] = mu_target / ws.g[i]
        ws.zu[i] = mu_target / ws.t[i]
    end
    _reset_counters!(ws)
    return ws
end

"""
    _factorize_corrected!(ws) -> Bool

Factorize `Q + λI + Θ`, inflating the working λ by 10× and refactoring on breakdown (the
standard IPOPT/HPIPM inertia correction), up to 6 retries. `ws.lambda` keeps the final
value for diagnostics.
"""
function _factorize_corrected!(ws::Workspace{T}) where {T}
    factorize!(ws) && return true
    for _ in 1:6
        ws.lambda = ws.lambda > zero(T) ? 10 * ws.lambda : T(1.0e-8)
        assemble_theta!(ws)
        factorize!(ws) && return true
    end
    return false
end


"""
    _kkt_solve_checked!(x, ws, rhs) -> Bool

`kkt_solve!`, plus the accuracy guard that makes `force_path = :auto` safe.

The SMW recovery `x = Θ⁻¹r − Θ⁻¹AᵀM⁻¹AΘ⁻¹r` is NOT backward stable: it is accurate while θ
is large but cancels catastrophically once θ collapses in the IPM endgame.

So the path is chosen by MEASUREMENT, per solve, not by the flop-count heuristic alone:
after every Woodbury solve `smw_fwderr!` estimates the RELATIVE FORWARD ERROR of `x` by one
step of iterative refinement, and if it exceeds `opts.smw_tol` the workspace switches to the
dense Cholesky path PERMANENTLY for the rest of this solve, refactorizes, and redoes this
same Newton solve. It never switches back — accuracy only degrades as θ collapses further.

When the estimate PASSES, the refinement correction is applied (`x .+= δ`) rather than
discarded: it is already computed, and it improves the accepted direction by 100–500×.

Only possible on a hybrid workspace (`force_path = :auto` that chose Woodbury, so both
paths' buffers exist). An explicit `force_path = :woodbury` is honoured literally and never
switches; stagnation detection handles the fallout there.

Returns `false` only if the post-switch dense factorization fails outright.
"""
function _kkt_solve_checked!(x::Vector{T}, ws::Workspace{T}, rhs::Vector{T}) where {T}
    kkt_solve!(x, ws, rhs)
    (ws.hybrid && ws.path_now === :woodbury) || return true
    ws.smw_resid = smw_fwderr!(ws.smw_del, ws, x, rhs, ws.smw_scr)
    if ws.smw_resid <= ws.opts.smw_tol
        @inbounds @simd for i in eachindex(x)
            x[i] += ws.smw_del[i]
        end
        return true
    end
    _ensure_dense!(ws)          # hybrid defers Q = AᵀA to here — the only place it can be needed
    ws.path_now = :dense
    ws.path_switched = true
    ws.switch_iter = ws.iters
    _factorize_corrected!(ws) || return false
    kkt_solve!(x, ws, rhs)
    return true
end

"""
`‖rd‖` after a step of length `α` along `dx, dzl, dzu`, without taking it: `rd` is affine in
the iterate, so `rd(α) = rd + α(Q dx + λ dx − dzl + dzu)` — no trial step, no restore.
Clobbers `ws.tmpn` (and `ws.ym` on the Woodbury path); costs one `qmul!`.
"""
function _rd_norm_after(ws::Workspace{T}, α::T) where {T}
    qmul!(ws.tmpn, ws, ws.dx)
    λ = ws.lambda_prob
    s = zero(T)
    @inbounds @simd for i in eachindex(ws.rd)
        r = ws.rd[i] + α * (ws.tmpn[i] + λ * ws.dx[i] - ws.dzl[i] + ws.dzu[i])
        s += r * r
    end
    return sqrt(s)
end

"""
    build_rhs!(ws, ctl, ctu; dual)

`ws.rhs = (dual ? −rd : 0) + ctl/g − ctu/t`, the right-hand side of `(Q + Θ) dx = rhs`.
`dual = false` gives the increment system (no `−rd`), for Gondzio correctors.
"""
function build_rhs!(ws::Workspace{T}, ctl::Vector{T}, ctu::Vector{T}; dual::Bool) where {T}
    @inbounds @simd for i in eachindex(ws.rhs)
        r = dual ? -ws.rd[i] : zero(T)
        ws.rhs[i] = r + ctl[i] / ws.g[i] - ctu[i] / ws.t[i]
    end
    return ws.rhs
end

"""Complementarity gap after an affine step of length `α`."""
function _mu_affine(ws::Workspace{T}, α::T) where {T}
    s = zero(T)
    @inbounds @simd for i in eachindex(ws.g)
        s += (ws.g[i] + α * ws.dg_a[i]) * (ws.zl[i] + α * ws.dzl_a[i]) +
            (ws.t[i] + α * ws.dt_a[i]) * (ws.zu[i] + α * ws.dzu_a[i])
    end
    return s / (2 * ws.p.n)
end

_scaled_resid(ws::Workspace{T}) where {T} = norm(ws.rd) / (one(T) + norm(ws.p.c))

"""
Merit used for best-iterate tracking: `max(rel_rd, μ/(1+|xᵀc|))`; requires a prior
`residuals!`. Uses the SAME scale as `converged` so best-iterate selection and the stopping
test agree.
"""
_merit(ws::Workspace{T}) where {T} = max(_scaled_resid(ws), mu(ws) / _mu_scale(ws))

"""Snapshot `x, zl, zu` into the `_best` buffers when the current merit improves on `ws.best_merit`."""
function _update_best!(ws::Workspace{T}) where {T}
    m = _merit(ws)
    if m < ws.best_merit
        ws.best_merit = m
        ws.best_iter = ws.iters
        copyto!(ws.x_best, ws.x)
        copyto!(ws.zl_best, ws.zl)
        copyto!(ws.zu_best, ws.zu)
    end
    return nothing
end

"""
Restore the best-seen iterate into `x, zl, zu` (and derived `g, t`) so the RETURNED point is
always the best one found, not wherever the loop happened to stop. No-op if no iterate was
ever recorded (`best_merit == typemax(T)`, e.g. immediate `NOTPOSDEF`).

Also counts `ws.active_bounds` here, so it describes the RETURNED point rather than whatever
the loop last touched.
"""
function _restore_best!(ws::Workspace{T}) where {T}
    ws.best_merit == typemax(T) && return nothing
    copyto!(ws.x, ws.x_best)
    copyto!(ws.zl, ws.zl_best)
    copyto!(ws.zu, ws.zu_best)
    l, u = ws.p.l, ws.p.u
    @inbounds @simd for i in eachindex(ws.x)
        ws.g[i] = ws.x[i] - l[i]
        ws.t[i] = u[i] - ws.x[i]
    end
    residuals!(ws)
    ws.resid = ws.best_merit
    ws.mu_final = mu(ws)
    ws.mu_scale = _mu_scale(ws)
    ws.iters = ws.best_iter
    nb = 0
    @inbounds for i in eachindex(ws.g)
        (ws.g[i] < T(1.0e-6) || ws.t[i] < T(1.0e-6)) && (nb += 1)
    end
    ws.active_bounds = nb
    return nothing
end

"""
    solve!(ws; warmstart = false) -> Status

Mehrotra predictor–corrector interior-point loop. Returns and records one of `OPTIMAL`,
`DEADLINE`, `MAXITER`, `STALLED`, `NOTPOSDEF`, `STAGNATED`; `ws.iters`, `ws.resid` and
`ws.elapsed_ms` are populated on every exit path.

The loop tracks the best iterate seen (by `max(rel_rd, μ/μ₀)`) in `ws.x_best`/`ws.zl_best`/
`ws.zu_best`, and every exit path restores it into `ws.x`/`ws.zl`/`ws.zu` before returning —
so on an ill-conditioned problem where the iteration eventually diverges, the caller gets the
best point found, not wherever the loop happened to stop, and `ws.resid` honestly reports it.
If `ws.best_merit` stops improving for `ws.opts.stall_window` consecutive iterations, the loop
stops early with `STAGNATED` rather than running to `MAXITER` on a diverged point.

Iterates are strictly interior by construction, so an early (`DEADLINE`) return still hands
back a feasible `x`.

`ws.opts.budget_ms` is checked twice per iteration — once at loop top, once after the affine
(predictor) solve — so an iteration that starts just under the deadline cannot run all the way
through the corrector, the Gondzio passes, and `take_step!` before it is caught. Worst-case
overshoot past `budget_ms` is bounded by the cost of one dense factorization plus one Newton
solve (the work between the two checks); an inertia-correction retry (`_factorize_corrected!`,
up to 6× on breakdown) can push it higher. The deadline is never checked mid-factorization or
mid-triangular-solve — see `budget_ms`'s docstring in `Options` for why and for measured costs.

`warmstart = true` keeps the ITERATE left by `set_warmstart!` (or by a prior solve) but still
resets every counter, the status, the best-iterate record, the path decision and the working
λ (`_reset_counters!`) — so a reused workspace can never report the previous solve's answer.
See `set_warmstart!` for why warm-starting an IPM is rarely a win.

The problem solved includes the Tikhonov term `½λ‖x‖²` when `ws.lambda_prob > 0` (see `Options`).
On a hybrid workspace (`force_path = :auto` that chose Woodbury) the path is re-decided by
measurement at every Newton solve — see `_kkt_solve_checked!`. `ws.path_switched` /
`ws.switch_iter` record whether and when the solver abandoned Woodbury for dense.

After the Mehrotra corrector, up to `opts.gondzio_correctors` centrality correctors refine the
direction against the SAME factorization (see `_gondzio!`); each is reverted if it does not
improve the step length.

A factorization breakdown triggers inertia correction (working λ ×10, up to 6 retries) before
`NOTPOSDEF` is returned, and a step that would inflate `‖rd‖` more than 10× is halved up to
5 times before the loop gives up with `STAGNATED`.
"""
function solve!(ws::Workspace{T}; warmstart::Bool = false) where {T}
    t0 = time_ns()
    warmstart ? _reset_counters!(ws) : initialize!(ws)
    residuals!(ws)
    _update_best!(ws)

    for k in 1:ws.opts.max_iter
        if (time_ns() - t0) / 1.0e6 >= ws.opts.budget_ms
            residuals!(ws)
            _update_best!(ws)
            ws.status = DEADLINE
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end
        ws.iters = k - 1

        # NOTE: StrictMode's per-call guarantees for this loop are asserted from OUTSIDE it —
        # src/verify.jl (precompile) and benchmark/audit/strictmode_audit.jl (gate), the same
        # placement PureBLAS uses. An inline `@assert_noalloc` here is self-defeating: with
        # checks enabled the check machinery itself allocates on every iteration, so it breaks
        # the very `@allocated solve! == 0` guarantee it claims to document (measured).
        residuals!(ws)
        _update_best!(ws)
        if converged(ws)
            ws.status = OPTIMAL
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        if ws.iters - ws.best_iter >= ws.opts.stall_window
            ws.status = STAGNATED
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        μ = mu(ws)
        if !(μ > zero(T))
            ws.status = STALLED
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        assemble_theta!(ws)
        if !_factorize_corrected!(ws)
            ws.status = NOTPOSDEF
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        # affine (predictor): ctl = −rcl, ctu = −rcu
        @inbounds @simd for i in eachindex(ws.ctl)
            ws.ctl[i] = -ws.rcl[i]
            ws.ctu[i] = -ws.rcu[i]
        end
        build_rhs!(ws, ws.ctl, ws.ctu; dual = true)
        if !_kkt_solve_checked!(ws.dx_a, ws, ws.rhs)
            ws.status = NOTPOSDEF
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end
        recover_directions!(ws.dg_a, ws.dt_a, ws.dzl_a, ws.dzu_a, ws, ws.dx_a, ws.ctl, ws.ctu)

        # second deadline check: the top-of-loop check alone lets an iteration that started
        # just under budget run to completion (factorization + corrector + Gondzio passes,
        # up to ~3.7 ms + more). `residuals!`/`_update_best!` are NOT repeated here — nothing
        # has changed `ws.x/g/t/zl/zu` since the top-of-loop call already recorded them.
        if (time_ns() - t0) / 1.0e6 >= ws.opts.budget_ms
            ws.status = DEADLINE
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        α_a = _step_length(ws, ws.dg_a, ws.dt_a, ws.dzl_a, ws.dzu_a, one(T))
        σ = min(one(T), (_mu_affine(ws, α_a) / μ)^3)

        # corrector
        @inbounds @simd for i in eachindex(ws.ctl)
            ws.ctl[i] = σ * μ - ws.rcl[i] - ws.dg_a[i] * ws.dzl_a[i]
            ws.ctu[i] = σ * μ - ws.rcu[i] - ws.dt_a[i] * ws.dzu_a[i]
        end
        build_rhs!(ws, ws.ctl, ws.ctu; dual = true)
        if !_kkt_solve_checked!(ws.dx, ws, ws.rhs)
            ws.status = NOTPOSDEF
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end
        recover_directions!(ws.dg, ws.dt, ws.dzl, ws.dzu, ws, ws.dx, ws.ctl, ws.ctu)

        α = _gondzio!(ws, step_length(ws), σ * μ)
        if α < T(1.0e-12)
            ws.iters = k
            ws.status = STALLED
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end
        # step-rejection safeguard: never let a bad solve amplify ‖rd‖ by more than 10×
        rd0 = norm(ws.rd)
        rejected = false
        for _ in 1:5
            _rd_norm_after(ws, α) <= 10 * rd0 && break
            α /= 2
            rejected = true
        end
        if rejected && _rd_norm_after(ws, α) > 10 * rd0
            ws.status = STAGNATED
            _restore_best!(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        take_step!(ws, α)
        ws.iters = k
    end

    residuals!(ws)
    _update_best!(ws)
    ws.status = MAXITER
    _restore_best!(ws)
    ws.elapsed_ms = (time_ns() - t0) / 1.0e6
    return ws.status
end
