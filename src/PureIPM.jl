module PureIPM

using LinearAlgebra
using PureBLAS
using StrictMode
using TypeContracts

include("types.jl")
include("residuals.jl")

export LSQBox, Options, Workspace, Status, setup

end # module
