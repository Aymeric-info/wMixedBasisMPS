#E0 of docs/06: conversions, and what the 1D code receives at M = 0

@testset "derived quantities" begin
    cyl = Cylinder(; Ly = 8.0, M = 4, r = 2, d0 = 8, dk = 4)
    @test lattice_spacing(cyl) == 0.25
    Λ = cutoffs(cyl)
    @test Λ.Λx ≈ 4π
    @test Λ.Λy ≈ 2π * 4.5 / 8
    @test Λ.η ≈ 9 * 0.25 / 8
    @test harmonic(0) == 0 && harmonic(4) ≈ 25 / 12
    #docs/07, "Realistic sizing": M_max = 10, 21, 41, 83 for Ly = 2, 4, 8, 16 at a = 0.0173
    @test round.(Int, max_modes.([2, 4, 8, 16], 0.0173)) == [10, 21, 41, 83]
end

@testset "a in, c out" begin
    cyl = Cylinder(; Ly = 4.0, M = 2, r = 2, d0 = 8, dk = 4)
    gas = BoseGas(cyl; μ = 1.0, a = 0.0173)
    @test gas.recipe === :R1p
    @test gas.c == calibrate(0.0173; r = 2, M = 2, Ly = 4.0, recipe = :R1p)
    @test BoseGas(cyl; μ = 1.0, a = 0.0173, recipe = :R1).c ≈ 2.99 atol = 0.01   # docs/07
    #the coupling follows the truncation
    finer = recalibrate(gas, Cylinder(; Ly = 4.0, M = 2, r = 3, d0 = 8, dk = 4))
    @test finer.a == gas.a && finer.c != gas.c
    @test finer.c == calibrate(0.0173; r = 3, M = 2, Ly = 4.0)
    fixed = BoseGas(cyl; μ = 1.0, c = 3.0)
    @test fixed.recipe === :fixed && isnan(fixed.a)
    @test recalibrate(fixed, finer.cyl).c == 3.0
    @test_throws ArgumentError BoseGas(cyl; μ = 1.0)
    @test_throws ArgumentError BoseGas(cyl; μ = 1.0, a = 0.01, c = 1.0)
    @test_throws ArgumentError BoseGas(cyl; μ = 1.0, c = -1.0)
end

@testset "validity window" begin
    cyl = Cylinder(; Ly = 4.0, M = 2, r = 2, d0 = 8, dk = 4)
    #a > 0.3 Δx
    @test_throws ArgumentError BoseGas(cyl; μ = 1.0, a = 0.1, recipe = :R1)
    #beyond the pole: M_max = 0.09 Ly/a
    @test_throws ArgumentError BoseGas(Cylinder(; Ly = 0.5, M = 3, r = 4, d0 = 4); μ = 1.0, a = 0.018, recipe = :R1)
    @test_logs (:warn, r"coarser than ξ/4") BoseGas(Cylinder(; Ly = 4.0, M = 1, r = 1, d0 = 4); μ = 1.0, a = 0.0173)
end

@testset "M = 0 is Lieb-Liniger at c/Ly" begin
    gas = BoseGas(Cylinder(; Ly = 3.0, M = 0, r = 2, d0 = 5); μ = 1.3, c = 2.4)
    p = lieb_liniger_parameters(gas)
    @test (p.μ, p.r, p.cutoff) == (1.3, 2, 4) && p.c ≈ 0.8
    @test_throws ArgumentError lieb_liniger_parameters(BoseGas(Cylinder(; Ly = 3.0, M = 1, r = 2, d0 = 5); μ = 1.0, c = 1.0))
end
