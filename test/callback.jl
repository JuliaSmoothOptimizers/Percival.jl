using ADNLPModels, Percival, Test

@testset "Test callback" begin
  @testset "Test callback unconstrained" begin
    f(x) = (x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2
    nlp = ADNLPModel(f, [-1.2; 1.0])
    function cb(nlp, solver, stats)
      if stats.iter == 4
        stats.status = :user
      end
    end
    stats = percival(nlp, verbose = 0, callback = cb)
    # just test that it runs
    @test stats.status != :unknown
  end

  @testset "Test callback equality-constrained" begin
    f(x) = (x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2
    nlp = ADNLPModel(f, [-1.2; 1.0], x -> [sum(x)], ones(1), ones(1))
    function cb(nlp, solver, stats)
      if stats.iter == 4
        stats.status = :user
      end
    end
    stats = percival(nlp, verbose = 0, callback = cb)
    @test stats.iter == 4
  end

  @testset "Test callback inequality-constrained" begin
    f(x) = (x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2
    nlp = ADNLPModel(f, [-1.2; 1.0], x -> [sum(x)], zeros(1), ones(1))
    function cb(nlp, solver, stats)
      if stats.iter == 4
        stats.status = :user
      end
    end
    stats = percival(nlp, verbose = 0, callback = cb)
    @test stats.iter == 4
  end
end

@testset "Constraint multiplier convention" begin
  # The stationarity condition for min x subject to x = 1 is 1 + y = 0.
  for (x0, y0, inity) in [(0.0, 0.0, false), (1.0, -1.0, false), (1.0, 3.0, true)]
    nlp = ADNLPModel(first, [x0], x -> [x[1]], [1.0], [1.0]; y0 = [y0])
    function callback(nlp, solver, stats)
      @test stats.multipliers_reliable
      @test stats.multipliers ≈ -solver.sub_pb.y
      if stats.iter == 0
        @test stats.multipliers ≈ [inity ? -1.0 : y0]
      end
    end
    stats = percival(nlp; callback, inity, verbose = 0)
    @test stats.status == :first_order
    @test stats.multipliers ≈ [-1.0]
    if x0 == 1.0
      @test stats.iter == 0
    end
  end
end
