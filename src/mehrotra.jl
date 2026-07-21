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
    ws.iters = 0
    ws.factorizations = 0
    ws.active_bounds = 0
    ws.resid = zero(T)
    ws.elapsed_ms = zero(T)
    ws.status = MAXITER
    ws.best_merit = typemax(T)
    ws.best_iter = 0
    ws.lambda = ws.opts.lambda
    return nothing
end

"""
    set_warmstart!(ws, x, zl, zu; delta = 1.0e-6) -> ws

Seed the iterate from a previous solution: `x` clamped strictly inside the box by `delta`,
`zl`/`zu` floored at `delta`, `g`/`t` recomputed, counters reset. Pass `warmstart = true` to
`solve!` to use it instead of `initialize!`.

HONESTLY: interior-point methods warm-start poorly, and this is not the recommended fast
path. Pushing the seed back into the interior resets μ to something comparable to a cold
start, so the barrier has to be re-walked either way; the measured saving is modest at best.
Seeding from a *well-centered intermediate* iterate (moderate μ, well away from the
boundary) works better than seeding from a converged solution, whose active bounds are
exactly the components this function has to push back off the boundary. Provided as an
option because callers ask for it, not because it is usually a win.
"""
function set_warmstart!(
        ws::Workspace{T}, x::Vector{T}, zl::Vector{T}, zu::Vector{T};
        delta::T = T(1.0e-6)
    ) where {T}
    l, u = ws.p.l, ws.p.u
    @inbounds for i in eachindex(ws.x)
        ws.x[i] = clamp(x[i], l[i] + delta, u[i] - delta)
        ws.g[i] = ws.x[i] - l[i]
        ws.t[i] = u[i] - ws.x[i]
        ws.zl[i] = max(zl[i], delta)
        ws.zu[i] = max(zu[i], delta)
    end
    ws.iters = 0
    ws.factorizations = 0
    ws.active_bounds = 0
    ws.resid = zero(T)
    ws.elapsed_ms = zero(T)
    ws.status = MAXITER
    ws.best_merit = typemax(T)
    ws.best_iter = 0
    ws.lambda = ws.opts.lambda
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
`‖rd‖` after a step of length `α` along `dx, dzl, dzu`, without taking it: `rd` is affine in
the iterate, so `rd(α) = rd + α(Q dx + λ dx − dzl + dzu)` — no trial step, no restore.
Clobbers `ws.tmpn` (and `ws.ym` on the Woodbury path); costs one `qmul!`.
"""
function _rd_norm_after(ws::Workspace{T}, α::T) where {T}
    qmul!(ws.tmpn, ws, ws.dx)
    λ = ws.opts.lambda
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

"""Merit used for best-iterate tracking: `max(rel_rd, μ/μ₀)`; requires prior `residuals!`+`mu0`."""
_merit(ws::Workspace{T}) where {T} = max(_scaled_resid(ws), mu(ws) / ws.mu0)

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
    ws.iters = ws.best_iter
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

`warmstart = true` skips `initialize!` and starts from whatever `set_warmstart!` (or a prior
solve) left in `ws`; see `set_warmstart!` for why that is rarely a win.

The problem solved includes the Tikhonov term `½λ‖x‖²` when `opts.lambda > 0` (see `Options`).
A factorization breakdown triggers inertia correction (working λ ×10, up to 6 retries) before
`NOTPOSDEF` is returned, and a step that would inflate `‖rd‖` more than 10× is halved up to
5 times before the loop gives up with `STAGNATED`.
"""
function solve!(ws::Workspace{T}; warmstart::Bool = false) where {T}
    t0 = time_ns()
    warmstart || initialize!(ws)
    residuals!(ws)
    ws.mu0 = max(mu(ws), eps(T))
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
        kkt_solve!(ws.dx_a, ws, ws.rhs)
        recover_directions!(ws.dg_a, ws.dt_a, ws.dzl_a, ws.dzu_a, ws, ws.dx_a, ws.ctl, ws.ctu)

        α_a = _step_length(ws, ws.dg_a, ws.dt_a, ws.dzl_a, ws.dzu_a, one(T))
        σ = min(one(T), (_mu_affine(ws, α_a) / μ)^3)

        # corrector
        @inbounds @simd for i in eachindex(ws.ctl)
            ws.ctl[i] = σ * μ - ws.rcl[i] - ws.dg_a[i] * ws.dzl_a[i]
            ws.ctu[i] = σ * μ - ws.rcu[i] - ws.dt_a[i] * ws.dzu_a[i]
        end
        build_rhs!(ws, ws.ctl, ws.ctu; dual = true)
        kkt_solve!(ws.dx, ws, ws.rhs)
        recover_directions!(ws.dg, ws.dt, ws.dzl, ws.dzu, ws, ws.dx, ws.ctl, ws.ctu)

        α = step_length(ws)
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
