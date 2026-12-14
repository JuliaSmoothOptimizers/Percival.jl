module TestMOI

using Test
import MathOptInterface as MOI
import NLPModelsJuMP
import NLPModelsModifiers
import Percival

function runtests(config; options = (), kwargs...)
  model = MOI.instantiate(Percival.Optimizer; with_bridge_type = Float64)
  MOI.set(model, MOI.Silent(), true)
  for (key, value) in options
    MOI.set(model, MOI.RawOptimizerAttribute(key), value)
  end
  MOI.Test.runtests(model, config; kwargs...)
end

@testset "Row and bound duals" begin
  src = MOI.Utilities.Model{Float64}()
  x, y = MOI.add_variables(src, 2)
  lb = MOI.add_constraint(src, x, MOI.GreaterThan(0.0))
  row = MOI.add_constraint(src, 1.0x + y, MOI.EqualTo(1.0))
  f = 3.0x + 2.0y
  MOI.set(src, MOI.ObjectiveFunction{typeof(f)}(), f)
  MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
  opt = MOI.instantiate(Percival.Optimizer)
  MOI.set(opt, MOI.Silent(), true)
  indices, _ = MOI.optimize!(opt, src)
  @test MOI.get(opt, MOI.DualStatus()) == MOI.FEASIBLE_POINT
  @test MOI.get(opt, MOI.ConstraintDual(), indices[row]) ≈ 2
  @test MOI.get(opt, MOI.ConstraintDual(), indices[lb]) ≈ 1
end

@testset "MathOptInterface" begin
  config = MOI.Test.Config(
    atol = 1e-4,
    rtol = 1e-4,
    optimal_status = MOI.LOCALLY_SOLVED,
    infeasible_status = MOI.LOCALLY_INFEASIBLE,
    exclude = Any[
      MOI.ConstraintBasisStatus,
      MOI.VariableBasisStatus,
      MOI.ConstraintName,
      MOI.VariableName,
      MOI.ObjectiveBound,
      MOI.SolverVersion,
      MOI.DualObjectiveValue,
    ],
  )
  # These problems supply first derivatives only.
  first_order = [
    r"^test_nonlinear_expression_multivariate_function$",
    r"^test_vector_nonlinear_oracle_no_hessian$",
  ]
  # The gradients of the quadratic constraints vanish at the default zero start.
  starts = [
    r"^test_quadratic_nonconvex_constraint_basic$" => ones(2),
    r"^test_quadratic_SecondOrderCone_basic$" => ones(3),
  ]
  exclude = [
    # Percival stalls when infeasibility is stationary at an active bound.
    r"^test_conic_(NormInfinityCone|NormOneCone)_INFEASIBLE$",
    r"^test_(conic_linear|linear)_INFEASIBLE(_2)?$",
    r"^test_solve_DualStatus_INFEASIBILITY_CERTIFICATE_(EqualTo|Interval)_(lower|upper)$",
    r"^test_solve_DualStatus_INFEASIBILITY_CERTIFICATE_(GreaterThan|LessThan)$",
    r"^test_solve_DualStatus_INFEASIBILITY_CERTIFICATE_VariableIndex_LessThan(_max)?$",
    # Percival or TRON reaches a limit on these unbounded LPs.
    r"^test_linear_DUAL_INFEASIBLE(_2)?$",
    r"^test_solve_TerminationStatus_DUAL_INFEASIBLE$",
    # SlackModel rejects constraint rows with two infinite bounds.
    r"^test_linear_open_intervals$",
    # HS109 reaches the iteration or time limit from the prescribed zero start.
    r"^test_nonlinear_expression_hs109$",
  ]
  runtests(config; exclude = [exclude; first_order; first.(starts)])
  runtests(
    config;
    include = first_order,
    options = ("subproblem_modifier" => NLPModelsModifiers.LBFGSModel,),
  )
  for (test, x) in starts
    runtests(config; include = [test], options = ("x" => x,))
  end
end

end
