module Percival

"""
    Percival.Optimizer

JuMP optimizer for Percival, available when NLPModelsJuMP is loaded.
"""
global Optimizer

include("AugLagModel.jl")
include("method.jl")

end # module
