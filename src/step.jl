"""
    max_step(v, dv) -> α

Largest `α ≥ 0` with `v + α·dv ≥ 0` componentwise; `Inf` when no component decreases.
"""
function max_step(v::Vector{T}, dv::Vector{T}) where {T}
    α = T(Inf)
    @inbounds @simd for i in eachindex(v, dv)
        if dv[i] < zero(T)
            s = -v[i] / dv[i]
            α = ifelse(s < α, s, α)
        end
    end
    return α
end

"""
    recover_directions!(dg, dt, dzl, dzu, ws, d, ctl, ctu)

Recover the bound-slack and multiplier directions from the primal direction `d` and the
complementarity targets `ctl`, `ctu`:

    dg = d ;  dt = −d ;  dzl = (ctl − zl∘dg)/g ;  dzu = (ctu − zu∘dt)/t

The outputs are passed in so the same routine serves the affine and corrector steps.
"""
function recover_directions!(
        dg::Vector{T}, dt::Vector{T}, dzl::Vector{T}, dzu::Vector{T},
        ws::Workspace{T}, d::Vector{T}, ctl::Vector{T}, ctu::Vector{T}
    ) where {T}
    @inbounds @simd for i in eachindex(d)
        dg[i] = d[i]
        dt[i] = -d[i]
        dzl[i] = (ctl[i] - ws.zl[i] * dg[i]) / ws.g[i]
        dzu[i] = (ctu[i] - ws.zu[i] * dt[i]) / ws.t[i]
    end
    return nothing
end

"""Fraction-to-boundary step over `g,t,zl,zu` for a given direction quadruple, scaled by `τ`."""
function _step_length(
        ws::Workspace{T}, dg::Vector{T}, dt::Vector{T}, dzl::Vector{T}, dzu::Vector{T}, τ::T
    ) where {T}
    α = min(
        max_step(ws.g, dg), max_step(ws.t, dt),
        max_step(ws.zl, dzl), max_step(ws.zu, dzu)
    )
    return min(one(T), τ * α)
end

"""Fraction-to-boundary step length for the corrector direction, using `ws.opts.tau`."""
step_length(ws::Workspace{T}) where {T} =
    _step_length(ws, ws.dg, ws.dt, ws.dzl, ws.dzu, ws.opts.tau)

"""Advance `x, g, t, zl, zu` by `α` along the corrector direction."""
function take_step!(ws::Workspace{T}, α::T) where {T}
    @inbounds @simd for i in eachindex(ws.x)
        ws.x[i] += α * ws.dx[i]
        ws.g[i] += α * ws.dg[i]
        ws.t[i] += α * ws.dt[i]
        ws.zl[i] += α * ws.dzl[i]
        ws.zu[i] += α * ws.dzu[i]
    end
    return nothing
end
