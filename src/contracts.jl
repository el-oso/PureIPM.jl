# Compile-time interface contract for the KKT backend surface (TypeContracts.jl + StrictMode.jl).
#
# Every Newton iteration goes through exactly three operations on the KKT system `Q + Θ`:
# assemble the barrier diagonal, factorize, solve. `Workspace` carries either factorization path
# (dense Cholesky, kkt_dense.jl; Woodbury/SMW, kkt_woodbury.jl) and dispatches on `path_now` at
# runtime, so the contract documents the surface a KKT backend must provide rather than the
# per-path internals. `@contract` checks method existence + inferred return types at PRECOMPILE
# time and is eliminated by the trimmer — zero runtime cost.
#
# `@strict_contract` (StrictMode) records that this surface additionally carries StrictMode's
# performance guarantees: these three run once (factorize/solve twice) per iteration on a warm
# workspace, so a stray allocation or type instability there is exactly what the `@allocated
# solve! == 0` gate exists to prevent. Verified by `@verify_strict Workspace` (verify.jl).

"""
    AbstractKKT

Supertype of PureIPM KKT backends: the object holding the `Q + Θ` system, its factorization
buffers, and the current iterate. `Workspace{T} <: AbstractKKT` is the concrete implementation.

The contract below is stated in `Vector{Float64}`, matching PureIPM v1's Float64-only scope
(spec §1). It is deliberately NOT parametric: `TypeContracts.@contract` supports a parametric
header (`AbstractKKT{V}`), but `StrictMode.@strict_contract` forwards the header through `esc(T)`
into a `push!` that EVALUATES it at module top level, so a parametric header raises
`UndefVarError: V` at precompile. Non-parametric is the form both macros accept.
"""
abstract type AbstractKKT end

function assemble_theta! end  # θᵢ = zlᵢ/gᵢ + zuᵢ/tᵢ + λ  (kkt_dense.jl)
function factorize! end       # factor (Q + Θ) on the current path; false on breakdown
function kkt_solve! end       # x = (Q + Θ)⁻¹ rhs from the stored factorization

@strict_contract AbstractKKT begin
    assemble_theta!(::Self)::Vector{Float64}
    factorize!(::Self)::Bool
    kkt_solve!(::Vector{Float64}, ::Self, ::Vector{Float64})::Vector{Float64}
end
