# Precompile-time contract verification for `Workspace`. Included LAST (after every KKT op and
# `solve!` are defined) because `@verify_strict` actually CALLS the ops it verifies.
#
# `@verify_strict` runs TypeContracts.@verify Workspace — the method surface + declared return
# types of `AbstractKKT` (contracts.jl) — AND `@strict` on each representative call (type-stable
# + allocation-free), since `AbstractKKT` is a @strict_contract. The @strict calls self-gate on
# the `checks_enabled` preference; the package ships fast mode (runtime @allocated/@inferred, no
# AllocCheck/JET dep) so they fire at PureIPM's OWN precompile. The guard skips the whole block
# under a full-mode environment where @strict wants the AllocCheck/JET backend that is not loaded
# during PureIPM's precompile — there the checks-on env (benchmark/audit) does the static proof.
#
# The probe problem is deliberately TINY (m = 8, n = 6) — this runs at every precompile. Values
# live in a `let`; only their types matter, so no Random dep. The bounds are finite and
# l < u componentwise (setup's requirement), and A is well conditioned by construction.
#
# `factorize!` is verified through a probe rather than directly: it bumps `ws.factorizations`
# and is called repeatedly by @strict, which is harmless but the probe keeps the intent explicit
# (assemble the diagonal the factorization consumes, then factor it) — a bare repeated
# `factorize!` would re-factor a Θ that assemble_theta! never refreshed.
_strict_factorize_probe(ws) = (assemble_theta!(ws); factorize!(ws))

if StrictMode.analysis_mode() === :fast || StrictMode.backend_available()
    let m = 8, n = 6,
            A = [i == j ? 2.0 : 1.0 / (i + j) for i in 1:m, j in 1:n],
            b = ones(m), c = fill(0.1, n), l = fill(-1.0, n), u = fill(1.0, n),
            ws = setup(A, b, c, l, u; opts = Options{Float64}(max_iter = 10, force_path = :dense)),
            rhs = ones(n), x = zeros(n)
        # Warm to steady state: an initialized iterate with a live factorization, which is the
        # state every hot-path call actually sees inside the Newton loop.
        solve!(ws)
        assemble_theta!(ws)
        factorize!(ws)
        kkt_solve!(x, ws, rhs)

        @verify_strict Workspace{Float64} begin
            assemble_theta!(ws)
            _strict_factorize_probe(ws)
            kkt_solve!(x, ws, rhs)
        end

        # The whole hot path, as one guarantee. `static = false` is EMPIRICAL mode, deliberately:
        # AllocCheck's static all-paths proof reports `time_ns()`'s `jl_hrtime` ccall (the anytime
        # deadline) and PureBLAS's lazily-grown-then-cached `_trsm_fused_buf` scratch as allocation
        # sites regardless of how warm the workspace is — 288 sites, none of which allocate a byte
        # in steady state (measured `@allocated solve! == 0`). The guarantee wanted here is "zero
        # allocations in warmed steady state", which is exactly what empirical mode checks.
        # These assertions live HERE and in benchmark/audit/strictmode_audit.jl rather than inside
        # `solve!`'s Newton loop: with checks enabled the check machinery allocates per iteration,
        # so an inline annotation would break the guarantee it documents.
        @assert_noalloc static = false solve!(ws)
        @assert_typestable solve!(ws)
    end
end
