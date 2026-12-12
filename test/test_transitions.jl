#step E9 of docs/06: embeddings between truncations (docs/04)

@testset "grow_modes conserves the energy at fixed coupling, M = $M → $(M + 1)" for M in 0:1
    cyl = Cylinder(; Ly = 3.7, M, r = 1, d0 = 4, dk = 3)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    #at M = 0 every site is neutral: charged virtual states would be disconnected from the others
    ψ = random_mps(cyl, U1Irrep, M == 0 ? ky_space(7) : ky_space(4, 2, 1))
    ψ2, cyl2 = grow_modes(ψ, cyl)
    @test cyl2.M == M + 1 && length(ψ2) == cellsize(cyl2)
    gas2 = recalibrate(gas, cyl2)
    @test gas2.c == gas.c
    @test expectation_value(ψ2, bose_cylinder(gas2)) ≈ expectation_value(ψ, bose_cylinder(gas)) rtol = 1e-11
    #the new modes are empty, the others untouched
    @test occupations(ψ2, cyl2) ≈ [occupations(ψ, cyl); 0; 0] atol = 1e-12
    @test entropy(ψ2)[1:cellsize(cyl)] ≈ entropy(ψ) rtol = 1e-8
    #a gas defined by its scattering length gets another coupling on the bigger cylinder
    gasa = BoseGas(cyl; μ = 1.0, a = 0.0173)
    @test recalibrate(gasa, cyl2).c > gasa.c
end

@testset "grow_modes without symmetry" begin
    cyl = Cylinder(; Ly = 3.7, M = 0, r = 1, d0 = 4, dk = 3)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    ψ = random_mps(cyl, Trivial, ℂ^5)
    ψ2, cyl2 = grow_modes(ψ, cyl)
    @test expectation_value(ψ2, bose_cylinder(Trivial, recalibrate(gas, cyl2))) ≈
        expectation_value(ψ, bose_cylinder(Trivial, gas)) rtol = 1e-11
end

@testset "refine_x at M = 0" begin
    #a dilute ground state at r = 0, refined to r = 1 at the same bare coupling
    cyl = Cylinder(; Ly = 1.0, M = 0, r = 0, d0 = 6)
    gas = BoseGas(cyl; μ = 1.0, c = 4.0)
    H0 = bose_cylinder(gas)
    ψ0, = groundstate(random_mps(cyl, U1Irrep, ky_space(6)), H0; tol = 1e-6)
    E0 = expectation_value(ψ0, H0)
    #the circuit is an exact embedding: with all the Schmidt values kept, the state with two sites
    #per cell has the same energy (2ʳH per site is an energy density at every r) and the same
    #number of particles per unit length
    ψ2, cyl1 = refine_x(ψ0, gas; χ = 120, single_site = false)
    @test cyl1.r == 1 && length(ψ2) == 2
    @test scalartype(ψ2) == Float64 && sectortype(ψ2) == U1Irrep
    gas1 = recalibrate(gas, cyl1)
    @test gas1.c == gas.c
    H1 = bose_cylinder(gas1)
    @test expectation_value(ψ2, repeat(H1, 2)) / 2 ≈ E0 rtol = 1e-10
    density2 = sum(real(expectation_value(ψ2, i => number_operator(U1Irrep, 0, 6))) for i in 1:2)
    @test density2 ≈ occupations(ψ0, cyl)[1] rtol = 1e-7
    #truncating the bonds costs energy accuracy, not exactness of the rest
    ψt, = refine_x(ψ0, gas; χ = 12, single_site = false)
    @test expectation_value(ψt, repeat(H1, 2)) / 2 ≈ E0 rtol = 1e-3
    #one site per cell: another state (a state invariant by Δx is not invariant by Δx/2), still a
    #variational state of the model at r = 1, to optimise from
    ψ1, = refine_x(ψ0, gas; χ = 12)
    @test length(ψ1) == 1 && sectortype(ψ1) == U1Irrep
    E1 = expectation_value(ψ1, H1)
    @test E1 ≈ E0 rtol = 0.1
    ψopt, = groundstate(ψ1, H1; tol = 1e-6)
    @test expectation_value(ψopt, H1) < min(E1, E0)
    #from a refined state L-BFGS needs no VUMPS stage; the two runs stop at the same gradient
    #norm on a gapless state, 2e-5 apart in energy
    ψwarm, = groundstate(ψ1, H1; tol = 1e-6, vumps_maxiter = 0)
    @test expectation_value(ψwarm, H1) ≈ expectation_value(ψopt, H1) rtol = 2e-4
    @test expectation_value(ψwarm, H1) < min(E1, E0)
    @test_throws ArgumentError refine_x(InfiniteMPS([ψ0.AL[1], ψ0.AL[1]]), gas; χ = 8)
end

#a random state with at most one boson per mode, written on d Fock states: the three layers of
#the circuit then put at most 4 bosons in a mode, and d = 5 makes the embedding exact
function dilute_random_mps(cyl::Cylinder, V)
    small = Cylinder(; cyl.Ly, cyl.M, cyl.r, d0 = 2, dk = 2)
    ψ = random_mps(small, U1Irrep, V)
    tensors = map(1:cellsize(cyl)) do i
        pad = isometry(physical_spaces(cyl)[i], physical_spaces(small)[i])
        @tensor t[-1 -2; -3] := ψ.AL[i][-1 1; -3] * pad[-2; 1]
    end
    return InfiniteMPS(tensors)
end

@testset "refine_x at M = $M: exact embedding through the transpositions" for M in 1:2
    cyl = Cylinder(; Ly = 2.3, M, r = 0, d0 = 5, dk = 5)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    ψ = dilute_random_mps(cyl, M == 1 ? ky_space(3, 1) : ky_space(1, 1))
    E0 = expectation_value(ψ, bose_cylinder(gas))
    #a random state has slowly decaying Schmidt values: 800 states keep them all at M = 1
    ψ2, fine = refine_x(ψ, gas; χ = M == 1 ? 800 : 400, trunc_err = 1e-12, single_site = false, work = 2000)
    W = cellsize(cyl)
    @test fine.r == 1 && fine.M == M && length(ψ2) == 2W
    @test scalartype(ψ2) == Float64 && sectortype(ψ2) == U1Irrep
    @test [physicalspace(ψ2, i) for i in 1:(2W)] == repeat(physical_spaces(fine), 2)
    H1 = bose_cylinder(recalibrate(gas, fine))
    @test expectation_value(ψ2, repeat(H1, 2)) / 2 ≈ E0 rtol = (M == 1 ? 1e-10 : 1e-5)
    #every transverse mode keeps its bosons, shared between the two slices
    occ = occupations(ψ2, fine)
    @test occ[1:W] + occ[(W + 1):(2W)] ≈ occupations(ψ, cyl) rtol = (M == 1 ? 1e-9 : 1e-5)
    #one slice per cell: a state of the model at r = 1 with the same sectors
    ψ1, = refine_x(ψ, gas; χ = 24)
    @test length(ψ1) == W && sectortype(ψ1) == U1Irrep && scalartype(ψ1) == Float64
    @test isfinite(expectation_value(ψ1, H1))
    @test any(c -> c != U1Irrep(0), sectors(left_virtualspace(ψ1, 1)))
end

@testset "refine_x at M = 1 without symmetry" begin
    cyl = Cylinder(; Ly = 2.3, M = 1, r = 0, d0 = 5, dk = 5)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    sym = dilute_random_mps(cyl, ky_space(2, 1))
    ψ = InfiniteMPS([TensorMap(convert(Array, A), ℂ^dim(space(A, 1)) ⊗ ℂ^5 ← ℂ^dim(space(A, 1))) for A in sym.AL])
    ψ2, fine = refine_x(ψ, gas; χ = 400, trunc_err = 1e-12, single_site = false, work = 1000)
    @test sectortype(ψ2) == Trivial
    @test expectation_value(ψ2, repeat(bose_cylinder(Trivial, recalibrate(gas, fine)), 2)) / 2 ≈
        expectation_value(ψ, bose_cylinder(Trivial, gas)) rtol = 1e-8
end

@testset "seed_sectors" begin
    #a state grown from M = 0 has neutral bonds only; seeding adds the momenta of the new modes to
    #every bond and changes the state at the order of the noise (to first order for the energy
    #too: a random state is not stationary)
    cyl = Cylinder(; Ly = 3.7, M = 0, r = 1, d0 = 4, dk = 3)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    ψ, cyl1 = grow_modes(random_mps(cyl, U1Irrep, ky_space(7)), cyl)
    H = bose_cylinder(recalibrate(gas, cyl1))
    seeded = seed_sectors(ψ, U1Space(1 => 2, -1 => 2); noise = 1e-5)
    @test all(i -> left_virtualspace(seeded, i) == U1Space(0 => 7, 1 => 2, -1 => 2), 1:3)
    @test expectation_value(seeded, H) ≈ expectation_value(ψ, H) rtol = 1e-4
    @test occupations(seeded, cyl1) ≈ occupations(ψ, cyl1) atol = 1e-4
    noisier = seed_sectors(ψ, U1Space(1 => 2, -1 => 2); noise = 1e-3)
    @test 1e-5 < abs(expectation_value(noisier, H) / expectation_value(ψ, H) - 1) < 1e-2
    @test scalartype(seeded) == Float64
    #without symmetry it only adds states
    dense = seed_sectors(random_mps(cyl, Trivial, ℂ^5), ℂ^3)
    @test dim(left_virtualspace(dense, 1)) == 8
end
