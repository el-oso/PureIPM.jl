"""
    diagnostics(ws) -> NamedTuple

Everything one solve is willing to say about itself, in aggregate form.

WHY THIS EXISTS: the questions that decide how this solver should be tuned — how `m` is
actually distributed, how often bounds are active at the optimum, what accuracy is
achievable on real data, whether the deadline binds in practice — cannot be answered before
deployment. No test problem generated here is evidence about the production distribution.
These diagnostics let production RUNS answer them: they are scalars only, so a site can log
and ship aggregates without any customer data ever leaving the customer site.

Fields: `n`, `m`, `path_initial` (the setup decision), `path_final` (what actually ran at
the end), `path_switched`, `iters`, `factorizations`, `lambda_work` (the working Tikhonov
weight after any inertia correction — `> lambda_prob` means correction fired), `lambda_prob`
(the PROBLEM's effective λ = `opts.lambda + opts.lambda_rel·tr(Q)/n`), `resid`, `mu`
(the RAW complementarity gap per bound pair at the returned iterate), `mu_scale` (the
`1 + |xᵀc|` it was judged against), `best_iter`, `active_bounds` (count at the RETURNED
iterate), `elapsed_ms`, `status`.

`resid` is a scaled merit; `mu` and `mu_scale` are reported alongside it so a caller can
always recover the absolute duality gap (`2n·mu`) rather than having to trust the scaling.

Valid after `solve!`; on a fresh `Workspace` the counters are zero and `resid`/`mu` are `NaN`.
"""
diagnostics(ws::Workspace) = (
    n = ws.p.n,
    m = ws.p.m,
    path_initial = ws.woodbury ? :woodbury : :dense,
    path_final = ws.path_now,
    path_switched = ws.path_switched,
    switch_iter = ws.switch_iter,
    iters = ws.iters,
    factorizations = ws.factorizations,
    lambda_prob = ws.lambda_prob,
    lambda_work = ws.lambda,
    resid = ws.resid,
    mu = ws.mu_final,
    mu_scale = ws.mu_scale,
    best_iter = ws.best_iter,
    active_bounds = ws.active_bounds,
    elapsed_ms = ws.elapsed_ms,
    status = ws.status,
)

"""
    diagnostics_json(ws) -> String

`diagnostics(ws)` as a one-line JSON object, for logging. Hand-rolled on purpose: one
`NamedTuple` of scalars does not justify a JSON dependency. Non-finite floats are emitted
as `null` (JSON has no NaN/Inf); symbols and the status enum as strings.
"""
function diagnostics_json(ws::Workspace)
    d = diagnostics(ws)
    io = IOBuffer()
    print(io, '{')
    for (i, k) in enumerate(keys(d))
        i > 1 && print(io, ',')
        print(io, '"', k, "\":", _json_scalar(d[k]))
    end
    print(io, '}')
    return String(take!(io))
end

_json_scalar(v::Bool) = v ? "true" : "false"
_json_scalar(v::Integer) = string(v)
_json_scalar(v::AbstractFloat) = isfinite(v) ? string(v) : "null"
_json_scalar(v) = string('"', v, '"')      # Symbol, Status
