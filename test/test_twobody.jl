#exit tests of docs/03 (step E2)
#elementwise comparison with the rounded values of the notes
close(x, y, tol) = all(abs.(x .- y) .< tol)

@testset "contact matrix" begin
    S = MB.contact_matrix(wMPS.Γ4_D6)
    @test S ≈ S'
    @test vec(sum(S; dims = 1)) ≈ [zeros(4); 1; zeros(4)] atol = 1e-12   # partition of unity
    @test S[5, 5] ≈ sum(wMPS.Γ4_D6[5, m, m] for m in 1:9)
    #rank 4: Σ_α α² φ_α = 0 on top of the symmetry α → -α (docs/03 reports 1e-7 and 5e-4)
    λ = eigvals(Symmetric(S))
    @test count(>(1e-12), λ) == 4
    @test λ[6] ≈ 1.18e-7 rtol = 0.01
    @test λ[7] ≈ 5.47e-4 rtol = 0.01
end

@testset "1. square lattice, parabolic dispersion, on-site contact: Mora-Castin K2" begin
    catalan = 0.915965594177219
    K2 = exp(-MB.EULER_GAMMA + 2 * catalan / π) / π
    @test K2 ≈ 0.320195 atol = 1e-6
    ĝ = MB.ghat_plane(q -> q^2, q -> 0.0, π, 0)
    for c in (0.5, 3.0, 40.0)   #a = K2 Δx exp(-2π/c), independent of c
        a = exp(-4π / MB.that(MB.TwoBodyKernel(ones(1, 1), ĝ), c) + log(2) - MB.EULER_GAMMA)
        @test a * exp(2π / c) ≈ K2 rtol = 1e-9
    end
end

@testset "2. first order: β" begin
    @test contact_beta(:D6) ≈ 0.17381 atol = 1e-5
    @test contact_beta(:D8) ≈ 0.1298 atol = 1e-4
    @test contact_beta(:D8) > 1 / π^2
    #ε - q² without cancellation: the Taylor branch joins the direct one
    for K in (wMPS.K6, vec(wMPS.K8))
        @test MB.dispersion_excess(0.2999999; K) ≈ MB.dispersion_excess(0.3; K) rtol = 1e-5
    end
    @test MB.dispersion_excess(1e-3) ≈ 0.146 * 1e-18 rtol = 0.01   # docs/01: ε = q² + 0.146 q⁶
    #first order of the exact T-matrix: 1/c_eff = 1/c - β Δx
    @test (1 / 1e-3 - 1 / effective_coupling(1e-3; r = 3)) * 8 ≈ contact_beta() rtol = 1e-3
end

@testset "3. Δx → 0: Result 1 of docs/02" begin
    c, Ly = 3.0, 4.0
    for M in (0, 1, 3)
        result1 = 1 / c + harmonic(M) / 2π
        @test 1 / (coupling_1d(c; r = 14, M, Ly) * Ly) ≈ result1 atol = 2e-5
        #Result 2: the first correction is -β (2M+1) Δx/Ly
        slope = (1 / (coupling_1d(c; r = 10, M, Ly) * Ly) - result1) * 2^10 * Ly / (2M + 1)
        @test slope ≈ -contact_beta() rtol = 2e-3
    end
    #R1 is the coupling of H_M at Δx = 0
    a, Ly, M = 0.0173, 4.0, 2
    @test coupling_1d(calibrate(a; r = 14, M, Ly, recipe = :R1); r = 14, M, Ly) ≈ cylinder_coupling_1d(a, Ly) rtol = 1e-4
end

@testset "4. Lieb-Liniger: the coupling that simulates c = 8" begin
    c0 = [lieb_liniger_coupling(8.0; r) for r in 2:5]
    @test close(c0, [5.90, 6.80, 7.36, 7.67], 6e-3)   # docs/07
    closed = [1 / (1 / 8 + contact_beta() * 2.0^-r) for r in 2:5]
    @test all(abs.(closed ./ c0 .- 1) .< 0.01)
    @test [effective_coupling(c; r) for (c, r) in zip(c0, 2:5)] ≈ fill(8.0, 4) rtol = 1e-12
    #at fixed c the wavelet model simulates a larger coupling
    @test effective_coupling(8.0; r = 3) > 8
    #energy dependence: 1/T = 1/(2c_eff) + 1/(4κ) + ρ κ² Δx³, ρ6 = 0.062 (docs/07)
    #at first order in c; the exact value grows with c (0.065 at c Δx = 2)
    ρ(c, κ) = (1 / effective_coupling(c; r = 0, κ) - 1 / effective_coupling(c; r = 0)) / (2 * κ^2)
    @test ρ(0.01, 0.005) ≈ 0.062 atol = 1e-3
    @test ρ(2.0, 0.005) > ρ(0.01, 0.005)
end

@testset "5. balanced plane: C_η(c)" begin
    cs = (1e-4, 1.0, 4.0, 16.0, 64.0)   # docs/07
    @test close([plane_constant(c; η = 0.5) for c in cs], [0.569, 0.566, 0.556, 0.523, 0.443], 1e-3)
    @test close([plane_constant(c; η = 1.0) for c in cs], [0.948, 0.940, 0.916, 0.844, 0.708], 1e-3)
    @test close([plane_constant(c; η = 2.0) for c in cs], [1.204, 1.189, 1.149, 1.035, 0.854], 1e-3)
    #the pole c = ∞. It is approached very slowly, because the smallest eigenvalue of the contact
    #matrix is 1e-7: a/Δx = 0.29 at c = 16, 0.79 at c = 1e7, 0.94 at the pole
    @test close([plane_constant(1e13; η) for η in (0.5, 1.0, 2.0)], [-0.094, 0.060, 0.144], 1e-3)
    @test plane_scattering_length(1e13) ≈ 0.94 atol = 0.005
    @test plane_scattering_length(16.0) ≈ 0.29 atol = 0.01
end

@testset "6. cylinder = plane up to the discreteness of k_y" begin
    #with a from the plane at the same cutoff Λy = 2π(M + ½)/Ly, the cylinder formula of Result 1
    #holds up to the remainder of the sum over k: H_M - ln(M + ½) - γ ≈ 1/(24 (M + ½)²) in the
    #continuum, reduced by the wavelet dispersion at the edge of the band. It is 1e-4 from M ≈ 8
    for (r, M, Ly) in ((2, 4, 4.5), (2, 8, 8.5), (3, 4, 2.25)), c in (1.0, 4.0)
        η = cutoffs(Cylinder(; Ly, M, r, d0 = 2)).η
        a = plane_scattering_length(c; η) * 2.0^-r
        mismatch = coupling_1d(c; r, M, Ly) / cylinder_coupling_1d(a, Ly) - 1
        remainder = harmonic(M) - log(M + 0.5) - MB.EULER_GAMMA
        @test 0.75 < mismatch / (-remainder / log(Ly / (2π * a))) < 1
        @test abs(mismatch) < (M == 8 ? 1.5e-4 : 6e-4)
    end
end

@testset "calibration recipes" begin
    a = 0.0173   # na² ≈ 1e-4, docs/07 "Realistic sizing"
    sizing = ((2, 1, 1, 3.29, 2.30), (2, 1, 2, 3.29, 2.71), (4, 2, 2, 2.99, 2.57), (8, 4, 2, 2.84, 2.49),
              (16, 8, 2, 2.77, 2.45), (16, 8, 1, 2.77, 2.20))
    for (Ly, M, r, cR1, cfirst) in sizing
        @test calibrate(a; r, M, Ly, recipe = :R1) ≈ cR1 atol = 8e-3
        @test calibrate(a; r, M, Ly, recipe = :first_order) ≈ cfirst atol = 6e-3
        #R1′ solves the two-body problem of H_{r,M} exactly
        c = calibrate(a; r, M, Ly, recipe = :R1p)
        @test coupling_1d(c; r, M, Ly) ≈ cylinder_coupling_1d(a, Ly) rtol = 1e-12
        @test cfirst - 0.01 < c < cR1
    end
    #narrow cylinders of E7 (docs/07)
    #close to the pole the coupling is sensitive to the last digit of a
    @test close([calibrate(a; r = 2, M, Ly = 1.5, recipe = :R1) for M in 1:3] ./ [3.87, 5.60, 7.96], 1, 3e-3)
    @test close([calibrate(a; r = 2, M, Ly = 1.0, recipe = :R1) for M in 1:3] ./ [5.16, 8.76, 16.4], 1, 8e-3)
    #R1′ tends to R1 as Δx → 0
    @test calibrate(a; r = 12, M = 2, Ly = 4.0) ≈ calibrate(a; r = 12, M = 2, Ly = 4.0, recipe = :R1) rtol = 2e-3
    #matching at the pair energy -2κ²: finite-energy correction -ζ(3)κ²Ly³/32π³ of 1/(2c_1D)
    ζ3, Ly, κ = 1.2020569031595942, 1.5, 0.3
    @test 1 / (2 * cylinder_coupling_1d(a, Ly; κ)) - 1 / (2 * cylinder_coupling_1d(a, Ly)) ≈ -ζ3 * κ^2 * Ly^3 / (32π^3) rtol = 0.02
    cκ = calibrate(a; r = 2, M = 2, Ly = 4.0, κ = 1.0)
    @test coupling_1d(cκ; r = 2, M = 2, Ly = 4.0, κ = 1.0) ≈ cylinder_coupling_1d(a, 4.0; κ = 1.0) rtol = 1e-12
    @test abs(cκ - calibrate(a; r = 2, M = 2, Ly = 4.0)) < 0.05
    #beyond the pole
    @test_throws ArgumentError calibrate(0.018; r = 4, M = 3, Ly = 0.5, recipe = :R1)
    @test_throws ArgumentError calibrate(0.018; r = 8, M = 6, Ly = 0.5, recipe = :R1p)
    @test_throws ArgumentError calibrate(1.0; r = 2, M = 0, Ly = 4.0)
    @test_throws ArgumentError calibrate(a; r = 2, M = 0, Ly = 4.0, recipe = :R2)
end
