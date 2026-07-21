"""
    _gondzio!(ws, α0, σμ) -> α

Gondzio multiple centrality correctors, in INCREMENT form, applied to the direction already
in `ws.dx/dg/dt/dzl/dzu` (Mehrotra predictor+corrector) whose step length is `α0`. Returns
the step length of the accepted direction — `α0` unchanged if no corrector improved it.

Each corrector costs ONE `kkt_solve!` against the ALREADY-COMPUTED factorization: two `trsv`
(~0.06 ms at n = 800) against a 3.66 ms dense factorization. It therefore deliberately calls
`kkt_solve!` and NOT `_kkt_solve_checked!` — the accuracy guard can switch paths and
refactorize, and a corrector that triggers a factorization has lost its entire reason to
exist. An inaccurate increment simply fails to improve `α` and is reverted.

Three details are what make this correct, and all three have been got wrong in drafts:

* the increment right-hand side carries NO `−rd` term (`build_rhs!(...; dual = false)`) —
  the current direction already satisfies the dual residual, re-applying it is a bug;
* the increment multipliers are recovered from `δx` ALONE, not from the accumulated `dx`;
* a corrector that does not improve `α` is DISCARDED and the loop stops, leaving the
  direction bit-identical to what it was before the corrector.

The candidate `direction + increment` is formed in the increment buffers and copied into the
direction buffers only once it has been accepted. The obvious alternative — accumulate in
place, then subtract the increment back off if `α` did not improve — is NOT exact: `x + δ − δ`
rounds whenever `δ` is small next to `x`, and it was measured leaving the "reverted" direction
differing from the original in most components. Discard-by-not-committing needs no snapshot
buffer and is exact by construction; an accepted corrector computes the same sum either way.

`ws.ctl`/`ws.ctu` are reused as the incremental complementarity targets: the Mehrotra
corrector's `recover_directions!` has already consumed them, and the next iteration rewrites
them from scratch.
"""
function _gondzio!(ws::Workspace{T}, α0::T, σμ::T) where {T}
    ws.opts.gondzio_correctors > 0 || return α0
    βmin = T(0.1) * σμ
    βmax = T(10) * σμ
    for _ in 1:ws.opts.gondzio_correctors
        αt = min(one(T), α0 + T(0.1))
        @inbounds @simd for i in eachindex(ws.ctl)
            vl = (ws.g[i] + αt * ws.dg[i]) * (ws.zl[i] + αt * ws.dzl[i])
            vu = (ws.t[i] + αt * ws.dt[i]) * (ws.zu[i] + αt * ws.dzu[i])
            ws.ctl[i] = clamp(vl, βmin, βmax) - vl
            ws.ctu[i] = clamp(vu, βmin, βmax) - vu
        end
        build_rhs!(ws, ws.ctl, ws.ctu; dual = false)
        kkt_solve!(ws.dx_c, ws, ws.rhs)
        recover_directions!(ws.dg_c, ws.dt_c, ws.dzl_c, ws.dzu_c, ws, ws.dx_c, ws.ctl, ws.ctu)
        @inbounds @simd for i in eachindex(ws.dx)
            ws.dx_c[i] += ws.dx[i]
            ws.dg_c[i] += ws.dg[i]
            ws.dt_c[i] += ws.dt[i]
            ws.dzl_c[i] += ws.dzl[i]
            ws.dzu_c[i] += ws.dzu[i]
        end
        α = _step_length(ws, ws.dg_c, ws.dt_c, ws.dzl_c, ws.dzu_c, ws.opts.tau)
        α > α0 || break
        copyto!(ws.dx, ws.dx_c)
        copyto!(ws.dg, ws.dg_c)
        copyto!(ws.dt, ws.dt_c)
        copyto!(ws.dzl, ws.dzl_c)
        copyto!(ws.dzu, ws.dzu_c)
        α0 = α
    end
    return α0
end
