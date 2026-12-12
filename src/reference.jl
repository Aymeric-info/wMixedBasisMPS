################################################################################################
#Exact and analytic references (docs/07): none of them uses an MPS
################################################################################################

"""
    lieb_liniger(μ, c; nodes=600)

Ground state of the Lieb-Liniger model H = ∫ ∂ψ⁺∂ψ + c ψ⁺ψ⁺ψψ - μψ⁺ψ in the grand canonical
ensemble, from the Yang-Yang equations at T = 0 (Gauss-Legendre with `nodes` points on the Fermi
sea). Returns `(; n, ω)`: the density and the grand potential ⟨H⟩/L per unit length.
`lieb_liniger(1, 8)` gives n = 0.3559945, ω = -0.2306614.
"""
function lieb_liniger(μ::Real, c::Real; nodes::Integer = 600)
    μ > 0 && c > 0 || throw(ArgumentError("lieb_liniger needs μ > 0 and c > 0"))
    x, w = gauss_legendre(nodes)
    function dressed(q)
        k, wk = q .* x, q .* w
        A = I - [2c / (c^2 + (k[i] - k[j])^2) * wk[j] / (2π) for i in 1:nodes, j in 1:nodes]
        return k, wk, A
    end
    #dressed energy at the Fermi point: it vanishes at the true Fermi momentum
    function edge(q)
        k, wk, A = dressed(q)
        ε = A \ (k .^ 2 .- μ)
        return q^2 - μ + sum(2c ./ (c^2 .+ (q .- k) .^ 2) .* wk .* ε) / (2π)
    end
    lo, hi = 1.0e-6 * sqrt(μ), 10 * sqrt(μ) + 10.0
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        edge(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    k, wk, A = dressed((lo + hi) / 2)
    ε = A \ (k .^ 2 .- μ)
    ρ = A \ fill(1 / (2π), nodes)
    return (; n = sum(wk .* ρ), ω = sum(wk .* ε) / (2π))
end

"""
    lieb_liniger_box(L, c; N=2)

Ground state energy of `N` Lieb-Liniger bosons (H = -Σ∂² + 2c Σ δ) in a box of length `L` with hard
walls, from the Bethe equations

    2 kⱼ L = 2π j - Σ_{l≠j} [θ(kⱼ - k_l) + θ(kⱼ + k_l)],   θ(k) = 2 atan(k/c),   E = Σⱼ kⱼ²,

solved by iteration from the Tonks-Girardeau momenta πj/L.
"""
function lieb_liniger_box(L::Real, c::Real; N::Integer = 2)
    θ(k) = 2 * atan(k / c)
    k = [π * j / L for j in 1:N]
    for _ in 1:10_000
        knew = [(2π * j - sum(θ(k[j] - k[l]) + θ(k[j] + k[l]) for l in 1:N if l != j; init = 0.0)) / (2L) for j in 1:N]
        done = maximum(abs, knew - k) < 1.0e-14 * maximum(k)
        k = (k + knew) / 2
        done && break
    end
    return sum(abs2, k)
end

"""
    mora_castin(μ, a)

Equation of state of the 2D Bose gas of scattering length `a` at T = 0 and fixed μ (Mora and
Castin, PRL 102, 180404; docs/07): returns `(; Ω, n)`, the grand potential per unit area and the
density, with ϵ = 1/ln[8/(μa²e^{2γ+1})],

    Ω/A = -(μ²/16π)[1/ϵ + ½ + (8I/π)ϵ],   n = (μ/8π)[1/ϵ + (8I/π)ϵ + (4I/π)ϵ²],   I ≈ 1.0005.
"""
function mora_castin(μ::Real, a::Real)
    ϵ = 1 / log(8 / (μ * a^2 * exp(2 * EULER_GAMMA + 1)))
    I0 = 1.0005
    return (; Ω = -μ^2 / (16π) * (1 / ϵ + 0.5 + 8 * I0 / π * ϵ),
            n = μ / (8π) * (1 / ϵ + 8 * I0 / π * ϵ + 4 * I0 / π * ϵ^2))
end

"""
    gross_pitaevskii(gas)

Mean field of the projected model at its bare coupling: `(; Ω, n, α)` with Ω/A = -μ²/4c, n = μ/2c
and α = √(μ Ly Δx/2c) the coherent amplitude of a k = 0 site. It is what a product state
(χ = 1) of coherent states gives, and it is not the physics: only mean field plus fluctuations
is independent of the cutoffs (docs/02).
"""
function gross_pitaevskii(gas::BoseGas)
    (; μ, c, cyl) = gas
    return (; Ω = -μ^2 / (4c), n = μ / (2c), α = sqrt(μ * cyl.Ly * lattice_spacing(cyl) / (2c)))
end

"""
    bogoliubov_fluctuation(cyl; μ, wavelet=:D6)

Gaussian correction e_fl to the mean-field grand potential per unit area of the projected model,

    e_fl = (1/(2 Ly Δx)) Σ_{|k|≤M} ∫dθ/2π [E - e - μ],   E = √(e(e + 2μ)),   e = ε(θ)/Δx² + k_y²,

so that Ω/A = -μ²/4c + e_fl at Bogoliubov level. It does not depend on c, and it diverges
logarithmically when both cutoffs grow: -(μ²/16π)[ln(2Λ²/μ) - ½] for a circular cutoff Λ. The
integrand of the k = 0 mode has a cusp at θ = 0 (the sound mode), so the trapezoidal rule only
converges as 1/N²: the value is good to about 1e-8.
"""
function bogoliubov_fluctuation(cyl::Cylinder; μ::Real, wavelet::Symbol = :D6)
    K, Δx = kinetic(wavelet), lattice_spacing(cyl)
    N = 2^14
    total = 0.0
    for k in (-cyl.M):cyl.M, j in 0:(N - 1)
        e = dispersion(2π * j / N; K) / Δx^2 + ky(cyl, k)^2
        #E - e - μ = -μ²/(E + e + μ) without cancellation
        total -= μ^2 / (sqrt(e * (e + 2μ)) + e + μ)
    end
    return total / N / (2 * cyl.Ly * Δx)
end

"""
    bogoliubov(gas)

Bogoliubov estimate of the projected model: `(; Ω, n)` with Ω/A = -μ²/4c + e_fl and
n = -∂(Ω/A)/∂μ at fixed bare coupling (finite difference).
"""
function bogoliubov(gas::BoseGas)
    Ω(μ) = -μ^2 / (4 * gas.c) + bogoliubov_fluctuation(gas.cyl; μ, gas.wavelet)
    h = 1.0e-4 * gas.μ
    return (; Ω = Ω(gas.μ), n = -(Ω(gas.μ + h) - Ω(gas.μ - h)) / (2h))
end
