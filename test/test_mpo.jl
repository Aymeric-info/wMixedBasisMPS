μ, λ = 2.0, 0.5

@testset "M = 0 is wMPS.quad_model, r = $r" for r in (0, 2)
    cyl = Cylinder(; Ly = 3.0, M = 0, r, d0 = 5)
    Href = wMPS.quad_model(Float64; μ, λ, r, cutoff = 4)
    ψ = random_mps(cyl, Trivial, ℂ^7)
    @test expectation_value(ψ, quad_cylinder(Trivial, cyl; μ, λ)) ≈ expectation_value(ψ, Href) rtol = 1e-12
    #with the K_y symmetry the only site, k = 0, is neutral
    ψ0 = random_mps(cyl, U1Irrep, ky_space(7))
    @test expectation_value(ψ0, quad_cylinder(U1Irrep, cyl; μ, λ)) ≈
        expectation_value(dense_mps(ψ0), Href) rtol = 1e-12
end

@testset "expectation_value is the sum over the cell" begin
    #the one-site model written with an artificially tripled cell (docs/05, docs/06 E5 (ii))
    cyl = Cylinder(; Ly = 3.0, M = 0, r = 1, d0 = 4)
    Ws, qs = wMixedBasisMPS.quad_jordan(cyl; μ, λ)
    P = ℂ^4
    H1 = jordan_mpo([P], Ws, qs)
    H3 = jordan_mpo(fill(P, 3), repeat(Ws, 3), repeat(qs, 3))
    ψ1 = InfiniteMPS(randn, Float64, [P], [ℂ^6])
    ψ3 = InfiniteMPS(fill(ψ1.AL[1], 3))
    @test expectation_value(ψ3, H3) ≈ 3 * expectation_value(ψ1, H1) rtol = 1e-12
end

#generic r and Ly: at r = 1 the prefactors 2·2ʳ, 2²ʳ and 2³ʳ, 2²ʳ⁺¹ coincide, at Ly = 4 so do
#(2πk/Ly)² and π²k²/Ly
@testset "product states against the Hamiltonian of docs/01, M = $M, r = $r" for (M, r, Ly) in ((1, 0, 3.7), (2, 2, 5.3))
    cyl = Cylinder(; Ly, M, r, d0 = 5, dk = 3)
    φs = [normalize(randn(localdim(cyl, k))) for k in modes(cyl)]
    @test expectation_value(product_mps(φs), quad_cylinder(Trivial, cyl; μ, λ)) ≈
        quad_product_energy(cyl, φs; μ, λ) rtol = 1e-12
end

@testset "graded MPO = dense MPO = local-operator MPO, M = $M, r = $r" for (M, r, Ly) in ((1, 0, 3.7), (2, 2, 5.3))
    cyl = Cylinder(; Ly, M, r, d0 = 4, dk = 3)
    ψ = random_mps(cyl, U1Irrep, ky_space(4, 2, 1))
    H = quad_cylinder(U1Irrep, cyl; μ, λ)
    E = expectation_value(ψ, H)
    @test expectation_value(dense_mps(ψ), quad_cylinder(Trivial, cyl; μ, λ)) ≈ E rtol = 1e-12
    @test expectation_value(ψ, quad_local(U1Irrep, cyl; μ, λ)) ≈ E rtol = 1e-12
    #8 hopping levels per transverse mode, 2 shared pairing levels, start and end
    @test all(i -> dim(left_virtualspace(H, i)) == 8 * cellsize(cyl) + 4, 1:cellsize(cyl))
end

@testset "jordan_mpo refuses inconsistent input" begin
    P = mode_space(U1Irrep, 1, 3)
    a = diagm(1 => sqrt.(1:2))
    W = Matrix{Union{Missing, Float64, Matrix{Float64}}}(missing, 3, 3)
    W[1, 1] = W[3, 3] = 1.0
    W[1, 2] = Matrix(a')
    W[2, 3] = a
    @test jordan_mpo([P], [W], [[0, 1, 0]]) isa InfiniteMPOHamiltonian
    #a⁺ on a k = 1 site raises K_y by 1: the level it leads to cannot be neutral
    @test_throws Exception jordan_mpo([P], [W], [[0, 0, 0]])
    Wlow = copy(W)
    Wlow[2, 1] = a
    @test_throws ArgumentError jordan_mpo([P], [Wlow], [[0, 1, 0]])
    @test_throws ArgumentError jordan_mpo([P], [W], [[1, 1, 0]])
    #a level with the identity at every site would silently be taken for a second "done" level
    Wid = copy(W)
    Wid[2, 2] = 1.0
    @test_throws ArgumentError jordan_mpo([P], [Wid], [[0, 1, 0]])
    Wcorner = copy(W)
    Wcorner[1, 1] = missing
    @test_throws ArgumentError jordan_mpo([P], [Wcorner], [[0, 1, 0]])
end
