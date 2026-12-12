#step E5 of docs/06: the MPO of the interacting gas in MPSKit

@testset "(i) M = 0, one-site cell = LL_D6_minimal" begin
    gas = BoseGas(Cylinder(; Ly = 3.0, M = 0, r = 2, d0 = 4); μ = 1.3, c = 2.4)
    Href = wMPS.LL_D6_minimal(Float64, Trivial; lieb_liniger_parameters(gas)...)
    ψ = InfiniteMPS(randn, Float64, [ℂ^4], [ℂ^7])
    E = expectation_value(ψ, Href)
    @test expectation_value(ψ, bose_cylinder(Trivial, gas)) ≈ E rtol = 1e-12
    ψ0 = random_mps(gas.cyl, U1Irrep, ky_space(7))
    @test expectation_value(ψ0, bose_cylinder(gas)) ≈ expectation_value(dense_mps(ψ0), Href) rtol = 1e-12
end

@testset "(ii) the energy is that of the cell" begin
    #M = 0 written with an artificially tripled cell: three times the energy of one site
    cyl = Cylinder(; Ly = 3.0, M = 0, r = 1, d0 = 4)
    terms = cylinder_terms(cyl; μ = 1.3, c = 2.4)
    #the same chain with three sites per cell: a term can start on each of them
    coeffs = Dict{Vector{Int}, Float64}()
    for (s, γ) in terms.coeffs, j in 0:2
        t = ones(Int, 15)
        t[(j + 1):(j + 5)] = s
        coeffs[t] = γ
    end
    tripled = TermList(coeffs, 3, 4, terms.labels, [0, 0, 0], 0)
    cyl3 = Cylinder(; Ly = 3.0, M = 1, r = 1, d0 = 4, dk = 4)
    H3 = automaton_mpo(Trivial, cyl3, slice_automaton(tripled), tripled.labels)
    H1 = term_mpo(Trivial, cyl, terms)
    ψ1 = InfiniteMPS(randn, Float64, [ℂ^4], [ℂ^6])
    ψ3 = InfiniteMPS(fill(ψ1.AL[1], 3))
    @test expectation_value(ψ3, H3) ≈ 3 * expectation_value(ψ1, H1) rtol = 1e-12
end

@testset "K_y MPO = dense MPO = term by term, M = $M" for (M, r, Ly) in ((1, 1, 3.7), (2, 2, 5.3))
    cyl = Cylinder(; Ly, M, r, d0 = 4, dk = 3)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    terms = cylinder_terms(gas)
    H = bose_cylinder(gas)
    ψ = random_mps(cyl, U1Irrep, ky_space(4, 2, 1))
    E = expectation_value(ψ, H)
    @test E ≈ term_energy(dense_mps(ψ), terms) rtol = 1e-12
    @test expectation_value(dense_mps(ψ), bose_cylinder(Trivial, gas)) ≈ E rtol = 1e-12
    #7 levels: not started, the grades 0..4, done
    @test all(i -> length(left_virtualspace(H, i)) == 7, 1:cellsize(cyl))
    #the twist θ of docs/05: H(θ) = H + 2ʳ[(2θ/Ly)(2π/Ly) K̂_y + (θ/Ly)² N̂], exactly
    θ = 0.37
    occ = occupations(ψ)
    @test expectation_value(ψ, bose_cylinder(gas; θ)) ≈
        E + 2.0^r * ((2θ / Ly) * (2π / Ly) * sum(modes(cyl) .* occ) + (θ / Ly)^2 * sum(occ)) rtol = 1e-12
end

@testset "(iii) finite cylinder = exact diagonalisation, M = $M, N = $N, K = $K" for (M, nslices, N, K) in
        ((0, 8, 2, 0), (1, 5, 2, 0), (1, 5, 3, 1), (2, 4, 2, 0))
    cyl = Cylinder(; Ly = 2.0, M, r = 1, d0 = N + 1, dk = N + 1)
    gas = BoseGas(cyl; μ = 0.3, c = 3.0)
    E_ed, = ed_groundstate(cylinder_terms(gas), cyl, nslices; N, K)
    ψ, E = finite_groundstate(gas, nslices; N, K, χ = 200, tol = 1e-12)
    @test E ≈ E_ed[1] atol = 1e-10
    #the particle number and the momentum are those of the sector
    occ = occupations(ψ, cyl)
    @test sum(occ) ≈ N atol = 1e-10
    @test sum(repeat(modes(cyl), nslices) .* occ) ≈ K atol = 1e-10
end

@testset "exact diagonalisation" begin
    cyl = Cylinder(; Ly = 2.0, M = 1, r = 1, d0 = 3, dk = 3)
    @test length(fock_basis(cyl, 5; N = 2, K = 0)) == 15 + 25    # pairs (0, 0) and (+1, -1)
    @test length(fock_basis(cyl, 5; N = 2, K = 2)) == 15         # two bosons in k = +1
    @test isempty(fock_basis(cyl, 5; N = 2, K = 3))
    #the local dimension caps the occupations
    @test length(fock_basis(Cylinder(; Ly = 2.0, M = 1, r = 1, d0 = 2, dk = 2), 5; N = 2, K = 2)) == 10
    #one particle: the hopping matrix of the open chain, per mode
    terms = cylinder_terms(cyl; μ = 0.7, c = 3.0)
    H, basis = ed_hamiltonian(terms, cyl, 6; N = 1, K = 1)
    hop = [abs(i - j) <= 4 ? 8 * wMPS.K6[1 + abs(i - j)] : 0.0 for i in 1:6, j in 1:6] + 2 * (π^2 - 0.7) * I
    @test Matrix(H) ≈ hop
    @test MB.ladder_element(3, 2, 1, 5) ≈ sqrt(3) * sqrt(3 * 4)
    @test MB.ladder_element(3, 2, 1, 4) == 0 && MB.ladder_element(0, 0, 1, 4) == 0
end
