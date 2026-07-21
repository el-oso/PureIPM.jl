module PureIPM

using LinearAlgebra
using PureBLAS
using StrictMode
using TypeContracts

include("contracts.jl")
include("types.jl")
include("residuals.jl")
include("kkt_dense.jl")
include("kkt_woodbury.jl")
include("step.jl")
include("mehrotra.jl")
include("gondzio.jl")
include("instrument.jl")
include("verify.jl")   # LAST: @verify_strict actually CALLS the ops it verifies

export LSQBox, Options, Workspace, Status, setup, solve!, set_warmstart!,
    diagnostics, diagnostics_json

end # module
