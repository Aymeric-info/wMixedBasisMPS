#reference values: Bogoliubov solution of the projected model, obtained by three independent
#routes (quadrature, real-space Williamson, BdG) that agree to 4e-12 (docs/07, "Quadratic toy model")

@testset "exact solution" begin
    cyl(M, r) = Cylinder(; Ly = 4.0, M, r, d0 = 2)
    @test quad_energy(cyl(0, 1); μ = 1.0, λ = 0.4) ≈ -0.073879061976908 atol = 1e-13
    @test quad_energy(cyl(1, 1); μ = 2.0, λ = 0.5) ≈ -0.157207887641408 atol = 1e-13
    @test quad_energy(cyl(2, 2); μ = 2.0, λ = 0.5) ≈ -0.234478009850479 atol = 1e-13
    @test quad_occupation(cyl(1, 1), 0; μ = 2.0, λ = 0.5) ≈ 0.012113336316234 atol = 1e-13
    @test quad_occupation(cyl(1, 1), -1; μ = 2.0, λ = 0.5) ≈ 0.003110444995745 atol = 1e-13
    @test quad_energy(cyl(2, 1); μ = 1.0, λ = 0.0) == 0
    @test quad_energy(cyl(1, 1); μ = 2.0, λ = -0.5) ≈ quad_energy(cyl(1, 1); μ = 2.0, λ = 0.5)
    @test_throws ArgumentError quad_energy(cyl(1, 1); μ = 1.0, λ = 0.5)
    @test_throws ArgumentError quad_cylinder(cyl(1, 1); μ = 1.0, λ = 0.5)
    @test_throws ArgumentError quad_occupation(cyl(1, 1), 2; μ = 2.0, λ = 0.5)
    #large r and small gap: the quadrature follows the correlation length (closed form at r = ∞,
    #M = 0: -0.140688430447 at μ = 1, λ = 0.49, and e(r) - e(∞) → λ² β6 2⁻ʳ with β6 = 0.173807)
    e10 = quad_energy(cyl(0, 10); μ = 1.0, λ = 0.49)
    @test (e10 + 0.14068843044721) / (0.49^2 * 2.0^-10) ≈ 0.173807 rtol = 1e-3
end

@testset "ground state, M = 0" begin
    μ, λ = 2.0, 0.5
    cyl = Cylinder(; Ly = 4.0, M = 0, r = 1, d0 = 9)
    H = quad_cylinder(U1Irrep, cyl; μ, λ)
    ψ, envs = groundstate(random_mps(cyl, U1Irrep, ky_space(9)), H)
    #nine Fock states and nine Schmidt values leave a weight below 1e-8 (docs/07), and the
    #truncations are variational
    @test 0 < expectation_value(ψ, H, envs) - quad_energy(cyl; μ, λ) < 1e-7
    @test only(occupations(ψ)) ≈ quad_occupation(cyl, 0; μ, λ) atol = 1e-6
    @test entropy(ψ, 1) ≈ 0.028677648523 atol = 1e-5 # docs/07
end

@testset "ground state with K_y sectors, M = 1" begin
    μ, λ = 2.0, 0.5
    cyl = Cylinder(; Ly = 4.0, M = 1, r = 1, d0 = 7, dk = 4)
    H = quad_cylinder(U1Irrep, cyl; μ, λ)
    ψ, envs = groundstate(random_mps(cyl, U1Irrep, ky_space(4, 2, 1)), H; expansions = 3)
    @test 0 < expectation_value(ψ, H, envs) - quad_energy(cyl; μ, λ) < 1e-5
    @test occupations(ψ) ≈ [quad_occupation(cyl, k; μ, λ) for k in modes(cyl)] atol = 1e-5
    #docs/07: the bond that splits the pair (+1, -1) costs 0.010613 more than the others
    S = entropy(ψ)
    @test S ≈ [0.040587166, 0.051199982, 0.040587166] atol = 2e-4
    @test S[2] - S[1] ≈ 0.010612817 atol = 1e-4
    #weights of the K_y sectors of the cut between two slices (docs/07), symmetric in ±K
    P = Dict(c.charge => sum(abs2, s) for (c, s) in pairs(entanglement_spectrum(ψ, 3)))
    @test P[0] ≈ 0.998556259 atol = 1e-5
    @test P[1] ≈ 7.213495e-4 atol = 1e-5
    @test P[-1] ≈ 7.213495e-4 atol = 1e-5
end

@testset "a virtual space without charges freezes the modes k ≠ 0" begin
    cyl = Cylinder(; Ly = 4.0, M = 1, r = 1, d0 = 4, dk = 3)
    @test occupations(random_mps(cyl, U1Irrep, ky_space(5)))[2:3] == [0, 0]
end
