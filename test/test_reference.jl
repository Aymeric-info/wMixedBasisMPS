#docs/07: the references themselves

@testset "Lieb-Liniger (Yang-Yang)" begin
    for (c, n, ω) in ((1, 0.7419579, -0.4157812), (8, 0.3559945, -0.2306614), (200, 0.3196671, -0.2128846))
        ll = lieb_liniger(1.0, c)
        @test ll.n ≈ n atol = 1e-7
        @test ll.ω ≈ ω atol = 1e-7
    end
    #scaling: lengths in units of 1/√μ
    @test lieb_liniger(4.0, 6.0).ω ≈ 8 * lieb_liniger(1.0, 3.0).ω rtol = 1e-9
    #n = -∂ω/∂μ
    h = 1e-4
    @test -(lieb_liniger(1 + h, 8.0).ω - lieb_liniger(1 - h, 8.0).ω) / 2h ≈ lieb_liniger(1.0, 8.0).n rtol = 1e-6
    #Tonks-Girardeau limit: free fermions, ω = -(2/3π) μ^{3/2}
    @test lieb_liniger(1.0, 1e6).ω ≈ -2 / (3π) rtol = 1e-5
end

@testset "Mora-Castin equation of state" begin
    #docs/07 "Targets"
    for (a, n, Ω) in ((0.0014, 0.529, -0.2745), (0.0048, 0.432, -0.2256), (0.0173, 0.333, -0.1761), (0.065, 0.235, -0.1265))
        mc = mora_castin(1.0, a)
        @test mc.n ≈ n atol = 2e-3
        @test mc.Ω ≈ Ω atol = 1e-3
    end
end

@testset "mean field and Bogoliubov of the projected model" begin
    cyl = Cylinder(; Ly = 4.0, M = 2, r = 2, d0 = 8, dk = 4)
    gas = BoseGas(cyl; μ = 1.0, c = 3.59)
    gp = gross_pitaevskii(gas)
    @test gp.Ω ≈ -0.070 atol = 1e-3   # docs/02
    @test gp.n ≈ 0.14 atol = 1e-3
    @test gp.α^2 ≈ gas.μ * cyl.Ly * lattice_spacing(cyl) / (2 * gas.c)
    μ = 1.0
    #independent of c, negative, and -μ² ln2/8π per doubling of both cutoffs
    e(M, r) = bogoliubov_fluctuation(Cylinder(; Ly = 8.0, M, r, d0 = 2); μ)
    @test e(4, 2) < 0
    @test e(64, 6) - e(32, 5) ≈ -log(2) / (8π) rtol = 0.05
    @test bogoliubov(gas).Ω ≈ gp.Ω + bogoliubov_fluctuation(cyl; μ = 1.0)
    @test bogoliubov(gas).n > gp.n
end
