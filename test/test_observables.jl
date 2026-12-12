#observables of docs/06 (E10) on states where they are known

@testset "product state" begin
    cyl = Cylinder(; Ly = 3.0, M = 1, r = 2, d0 = 6, dk = 3)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    φ = normalize(randn(6))
    a = diagm(1 => sqrt.(1:5))
    V = U1Space(0 => 1)
    Ps = physical_spaces(cyl)
    ψ = InfiniteMPS([TensorMap(reshape(i == 1 ? φ : [1.0; 0; 0], 1, :, 1), V ⊗ P ← V) for (i, P) in enumerate(Ps)])
    H = bose_cylinder(gas)
    obs = measure(ψ, H, environments(ψ, H), gas)
    @test obs.E ≈ expectation_value(ψ, H)
    @test obs.Ω ≈ obs.E / 3
    @test obs.occ ≈ [dot(φ, a' * a * φ), 0, 0] atol = 1e-12
    @test obs.n ≈ dot(φ, a' * a * φ) / (3 * 0.25)
    @test obs.a0 ≈ dot(φ, a * φ)
    @test obs.n0 ≈ dot(φ, a * φ)^2 / (3 * 0.25)
    @test obs.S ≈ zeros(3) atol = 1e-12
    @test obs.PK == Dict(0 => 1.0) && obs.K2 == 0
    @test obs.χ == [1, 1, 1]
    #no correlations beyond the mean field: g1 = ⟨a⁺⟩⟨a⟩
    @test g1(ψ, cyl, 3) ≈ fill(dot(φ, a * φ)^2, 3)
end

@testset "quadratic toy model: sector weights" begin
    #the ground state of the toy model at M = 1 (docs/07): P(K_A = ±1) = 7.2e-4 each
    μ, λ = 2.0, 0.5
    cyl = Cylinder(; Ly = 4.0, M = 1, r = 1, d0 = 7, dk = 4)
    H = quad_cylinder(U1Irrep, cyl; μ, λ)
    ψ, = groundstate(random_mps(cyl, U1Irrep, ky_space(4, 2, 1)), H; expansions = 2)
    P = momentum_weights(ψ)
    @test sum(values(P)) ≈ 1
    @test P[1] ≈ P[-1] rtol = 1e-3
    @test P[1] ≈ 7.213495e-4 atol = 2e-5
    @test occupations(ψ, cyl) ≈ occupations(ψ)
    #one-body correlations of the k = 0 mode against the Bogoliubov solution:
    #⟨a⁺ₙ aₙ₊ₛ⟩ is the mean over θ of cos(sθ) (A/E - 1)/2, A = 4ʳε(θ) + μ, E = √(A² - 4λ²)
    exact = map(1:3) do s
        sum(1:4096) do j
            θ = 2π * j / 4096
            A = 4.0^cyl.r * MB.dispersion(θ) + μ
            cos(s * θ) * (A / sqrt(A^2 - 4λ^2) - 1) / 2
        end / 4096
    end
    @test g1(ψ, cyl, 3) ≈ exact atol = 2e-5
    @test abs(exact[1]) > 1e-3 && abs(exact[1] - exact[2]) > 1e-3   # the test sees the slice offset
end
