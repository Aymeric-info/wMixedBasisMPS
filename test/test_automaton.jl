#step E4 of docs/06: the slice-graded automaton (docs/05)

@testset "ranks and certificate, M = $M" for M in 0:2
    cyl = Cylinder(; Ly = 4.0, M, r = 2, d0 = 4, dk = 3)
    terms = cylinder_terms(cyl; μ = 1.0, c = 3.0)
    aut = slice_automaton(terms)
    dims = bond_dimensions(aut)
    @test dims[end] == 45 + 128M                   # between two slices
    @test automaton_residual(aut, terms) < 1e-12
    @test spurious_residual(aut, terms) < 1e-12
    #exact linear dependencies only: 9 orders of magnitude between the directions kept (≥ 1e-4,
    #docs/05) and discarded, and every prefix in the span of its states
    @test aut.kept > 1e-4 && aut.dropped < 1e-12 && aut.span < 1e-12
    if M == 0
        @test minimal_ranks(terms) == [36]
        #the same automaton as wMPS (43 states in the grades 1..4: 7, 14, 15, 7)
        @test [length(c) for c in aut.charges[1]] == [7, 14, 15, 7, 0]
    elseif M == 1
        @test dims == [190, 186, 173]
        @test minimal_ranks(terms) == [155, 157, 140]   # docs/05, the cut between slices last
    else
        @test dims == [352, 352, 334, 322, 301]
    end
    #between two slices the states come in pairs of opposite ΔK_y (reflection y → -y)
    for charges in aut.charges[end]
        @test sort(charges) == sort([(n, -k) for (n, k) in charges])
    end
end

@testset "independent of the prefactors" begin
    #structural ranks at high resolution and weak coupling, where 2³ʳK/(2²ʳcΓ4/Ly) is largest
    for (r, c, Ly) in ((6, 0.05, 16.0), (0, 50.0, 1.0))
        terms = cylinder_terms(Cylinder(; Ly, M = 1, r, d0 = 4, dk = 3); μ = 1.0, c)
        aut = slice_automaton(terms)
        @test bond_dimensions(aut) == [190, 186, 173]
        @test automaton_residual(aut, terms) < 1e-12
        @test aut.kept > 1e-4 && aut.dropped < 1e-12
    end
end

@testset "D8" begin
    terms = cylinder_terms(Cylinder(; Ly = 4.0, M = 0, r = 2, d0 = 4); μ = 1.0, c = 3.0, wavelet = :D8)
    aut = slice_automaton(terms)
    @test bond_dimensions(aut) == [84]              # as wMPS.LL_D8_minimal
    @test automaton_residual(aut, terms) < 1e-12
    #Γ4 of D8 is tabulated to 1e-10 only: the discarded directions are its noise
    @test aut.kept > 1e-6 && aut.dropped < 1e-10
end

@testset "term lists that are not anchored or not conserving are refused" begin
    labels = [(0, 0), (1, 0), (0, 1), (1, 1)]
    bad(coeffs) = TermList(coeffs, 2, 1, labels, [0, 1], length(coeffs))
    @test_throws ArgumentError slice_automaton(bad(Dict([1, 1, 2, 3] => 1.0)))   # starts on the second slice
    @test_throws ArgumentError slice_automaton(bad(Dict([2, 1, 2, 1] => 1.0)))   # creates two particles
    @test_throws ArgumentError slice_automaton(bad(Dict([2, 3, 1, 1] => 1.0)))   # changes K_y
    @test_throws ArgumentError slice_automaton(bad(Dict([2, 3, 1] => 1.0)))
    ok = slice_automaton(bad(Dict([2, 1, 3, 1] => 0.5, [3, 1, 2, 1] => 0.5, [4, 1, 1, 1] => -1.0)))
    @test bond_dimensions(ok) == [4, 4]
end
