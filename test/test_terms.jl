#step E3 of docs/06: the term list of H_{r,M} (docs/05)

@testset "M = 0 is LL_terms at c/Ly" begin
    cyl = Cylinder(; Ly = 3.0, M = 0, r = 2, d0 = 4)
    terms = cylinder_terms(cyl; μ = 1.3, c = 2.4)
    _, _, index = wMPS.boson_alphabet(Float64, 3, 2, 2)
    ll, R = wMPS.LL_terms(wMPS.K6, wMPS.Γ4_D6, index; μ = 1.3, c = 0.8, r = 2)
    @test terms.R == R == 4 && terms.W == 1
    @test keys(terms.coeffs) == keys(ll)
    @test maximum(abs(terms.coeffs[s] - ll[s]) for s in keys(ll)) < 1e-13
end

@testset "monomials per window, M = $M" for (M, quartic) in ((0, 369), (1, 7_011), (2, 31_365), (3, 85_239))
    cyl = Cylinder(; Ly = 4.0, M, r = 1, d0 = 4, dk = 3)
    terms = cylinder_terms(cyl; μ = 1.0, c = 3.0)
    #9 one-body monomials per mode: on-site, and the hoppings to 4 slices in both orders
    @test terms.ncontributions == quartic + 9 * cellsize(cyl)
    #momentum conservation without modulo: 369 Σ_Q N(Q)², N(Q) the number of pairs of total momentum Q
    @test quartic == 369 * sum(count(k -> abs(Q - k) <= M, -M:M)^2 for Q in (-2M):(2M))
    @test all(s -> any(!=(1), @view s[1:terms.W]), keys(terms.coeffs))   # anchored on the first slice
    @test all(length(s) == 5 * terms.W for s in keys(terms.coeffs))
    #Hermitian, and every monomial conserves N and K_y
    @test maximum(abs(γ - get(terms.coeffs, MB.adjoint_string(terms, s), NaN)) for (s, γ) in terms.coeffs) < 1e-12 * maximum(abs, values(terms.coeffs))
    @test all(s -> reduce(.+, [MB.operator_charge(terms, o, i) for (i, o) in enumerate(s)]) == (0, 0), keys(terms.coeffs))
end

@testset "prefactors" begin
    #the coefficient of a⁺_{0,k} a_{0,k} and of the on-site (a⁺)²a² of the mode k = 0
    r, Ly, μ, c = 2, 5.3, 1.3, 2.4
    cyl = Cylinder(; Ly, M = 1, r, d0 = 4, dk = 3)
    terms = cylinder_terms(cyl; μ, c)
    index = Dict(l => i for (i, l) in enumerate(terms.labels))
    onsite(pos, label) = (s = ones(Int, 15); s[pos] = index[label]; terms.coeffs[s])
    @test onsite(1, (1, 1)) ≈ 2.0^(3r) * wMPS.K6[1] - 2.0^r * μ
    @test onsite(2, (1, 1)) ≈ 2.0^(3r) * wMPS.K6[1] + 2.0^r * ((2π / Ly)^2 - μ)
    @test onsite(1, (2, 2)) ≈ 2.0^(2r) * c / Ly * wMPS.Γ4_D6[5, 5, 5]
    #a⁺₊a⁺₋a₀a₀ on one slice, and its two orders of the creators
    s = ones(Int, 15)
    s[1], s[2], s[3] = index[(0, 2)], index[(1, 0)], index[(1, 0)]
    @test terms.coeffs[s] ≈ 2 * 2.0^(2r) * c / Ly * wMPS.Γ4_D6[5, 5, 5]
    #a gas gives its own parameters
    gas = BoseGas(cyl; μ, c)
    @test cylinder_terms(gas).coeffs == terms.coeffs
    #hooks: twist and one-body energies
    θ = 0.3
    twisted = cylinder_terms(cyl; μ, c, θ)
    s = ones(Int, 15)
    s[3] = index[(1, 1)]
    @test twisted.coeffs[s] - terms.coeffs[s] ≈ 2.0^r * (((-2π + θ) / Ly)^2 - (2π / Ly)^2)
    @test cylinder_terms(cyl; μ, c, onebody = k -> (2π * k / Ly)^2 - μ).coeffs == terms.coeffs
end

@testset "coherent state against the continuum functional, M = $M" for M in 1:2
    #a coherent state with the same real amplitude α_k on every slice is ψ(x, y) = 2^{r/2} φ(y),
    #φ = Σ_k α_k e_k(y), uniform in x by the partition of unity. Its energy per slice of 2ʳH,
    #2ʳ Σ_k (k_y² - μ) α_k² + 2²ʳ c ∫dy |φ|⁴, is written here from the continuum Hamiltonian, by
    #quadrature in y: independent of the enumeration of the momenta and of Γ4
    r, Ly, μ, c = 2, 5.3, 1.3, 2.4
    terms = cylinder_terms(Cylinder(; Ly, M, r, d0 = 4, dk = 3); μ, c)
    α = Dict(k => 0.3 * randn() for k in (-M):M)
    amplitude(i, o) = α[terms.ks[mod1(i, terms.W)]]^sum(terms.labels[o])   # ⟨(a⁺)ᵖ aᑫ⟩ = α^(p+q)
    E = sum(γ * prod(amplitude(i, o) for (i, o) in enumerate(s)) for (s, γ) in terms.coeffs)
    φ(y) = sum(α[k] * cis(2π * k * y / Ly) for k in (-M):M) / sqrt(Ly)
    quartic = 4.0^r * c * Ly * sum(abs2(φ(Ly * j / 64))^2 for j in 1:64) / 64
    onebody = 2.0^r * sum(((2π * k / Ly)^2 - μ) * α[k]^2 for k in (-M):M)
    @test E ≈ onebody + quartic rtol = 1e-11
end
