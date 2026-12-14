module PercivalNLPModelsJuMPExt

import MathOptInterface as MOI
import NLPModelsJuMP
import Percival

function __init__()
  optimizer = MOI.OptimizerWithAttributes(NLPModelsJuMP.Optimizer, "solver" => Percival.percival)
  setglobal!(Percival, :Optimizer, optimizer)
  return
end

end
