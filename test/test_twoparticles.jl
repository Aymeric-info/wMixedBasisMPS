#step E6 of docs/06: two particles end to end, DMRG against the projected two-body problem

@testset "DMRG = ED on a long cylinder, M = $M" for (M, nslices) in ((0, 24), (1, 16))
    gas = BoseGas(Cylinder(; Ly = 2.0, M, r = 1, d0 = 3, dk = 3); μ = 0.0, a = 0.0173)
    E_ed, = ed_groundstate(cylinder_terms(gas), gas.cyl, nslices; N = 2)
    ψ, E = finite_groundstate(gas, nslices; N = 2, χ = 60, tol = 1e-12)
    @test E ≈ E_ed[1] rtol = 1e-8
end

@testset "two bosons in a box: Lieb-Liniger at the 1D coupling of the cylinder" begin
    #box of length L in the continuum: two-body energy from the Bethe equations with hard walls.
    #The wavelet box has soft walls, so its length is read on the one-body ground state, and the
    #comparison is on the interaction shift E₂ - 2E₁
    a, Ly, r, nslices = 0.0173, 2.0, 1, 40
    shifts = map(0:2) do M
        gas = BoseGas(Cylinder(; Ly, M, r, d0 = 3, dk = 3); μ = 0.0, a)
        terms = cylinder_terms(gas)
        E1 = ed_groundstate(terms, gas.cyl, nslices; N = 1)[1][1] / 2^r
        E2 = ed_groundstate(terms, gas.cyl, nslices; N = 2)[1][1] / 2^r
        L = π / sqrt(E1)
        (E2 - 2 * E1, lieb_liniger_box(L, cylinder_coupling_1d(a, Ly)) - 2 * (π / L)^2)
    end
    #with the R1′ coupling the two-body energy does not depend on M, and it is the continuum one
    for (measured, bethe) in shifts
        @test measured ≈ bethe rtol = 2e-3
    end
    @test maximum(first.(shifts)) / minimum(first.(shifts)) - 1 < 2e-4
    #at fixed bare coupling it drifts with H_M (docs/02)
    drift = map(0:2) do M
        gas = BoseGas(Cylinder(; Ly, M, r, d0 = 3, dk = 3); μ = 0.0, c = 2.4)
        terms = cylinder_terms(gas)
        ed_groundstate(terms, gas.cyl, nslices; N = 2)[1][1] - 2 * ed_groundstate(terms, gas.cyl, nslices; N = 1)[1][1]
    end
    @test drift[1] > 1.05 * drift[2] && drift[2] > 1.015 * drift[3]
end
