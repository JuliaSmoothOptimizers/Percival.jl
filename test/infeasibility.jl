using Test
import ADNLPModels
import Percival

@testset "Infeasibility at an active bound" begin
  # The least violation of x = -1 subject to x ≥ 0 is attained at x = 0.
  nlp = ADNLPModels.ADNLPModel(x -> x[1]^2, [0.0], [0.0], [Inf], x -> [x[1]], [-1.0], [-1.0])
  stats = Percival.percival(nlp)
  @test stats.status == :infeasible
  @test only(stats.solution) ≈ 0 atol = 1e-8
  @test stats.primal_feas ≈ 1
end
