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
    return nothing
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
    solve!(ws) -> Status

Mehrotra predictor–corrector interior-point loop. Returns and records one of `OPTIMAL`,
`DEADLINE`, `MAXITER`, `STALLED`, `NOTPOSDEF`; `ws.iters`, `ws.resid` and `ws.elapsed_ms`
are populated on every exit path.

Iterates are strictly interior by construction, so an early (`DEADLINE`) return still hands
back a feasible `x`.
"""
function solve!(ws::Workspace{T}) where {T}
    t0 = time_ns()
    initialize!(ws)
    residuals!(ws)
    ws.mu0 = max(mu(ws), eps(T))

    for k in 1:ws.opts.max_iter
        if (time_ns() - t0) / 1.0e6 >= ws.opts.budget_ms
            residuals!(ws)
            ws.status = DEADLINE
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            ws.resid = _scaled_resid(ws)
            return ws.status
        end
        ws.iters = k - 1

        residuals!(ws)
        if converged(ws)
            ws.status = OPTIMAL
            ws.resid = _scaled_resid(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        μ = mu(ws)
        if !(μ > zero(T))
            ws.status = STALLED
            ws.resid = _scaled_resid(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end

        assemble_theta!(ws)
        if !factorize!(ws)
            ws.status = NOTPOSDEF
            ws.resid = _scaled_resid(ws)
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
            ws.resid = _scaled_resid(ws)
            ws.elapsed_ms = (time_ns() - t0) / 1.0e6
            return ws.status
        end
        take_step!(ws, α)
        ws.iters = k
    end

    residuals!(ws)
    ws.status = MAXITER
    ws.resid = _scaled_resid(ws)
    ws.elapsed_ms = (time_ns() - t0) / 1.0e6
    return ws.status
end
