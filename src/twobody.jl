################################################################################################
#Two-body problem of the projected contact: the bare coupling c as a function of the scattering
#length a
#
#On the scaling functions the contact c ψ⁺ψ⁺ψψ is no longer a contact, but its T-matrix is still
#exact. With D the restriction of a two-body wavefunction to the diagonal, Ψ ↦ Ψ(x, x), the
#projected potential is V = 2c D⁺D. At zero total momentum a pair is described by f(α), the
#amplitude of two particles α sites apart, |α| ≤ w, and
#
#    V = 2c S,   S[α, β] = ∫₀¹ φ_α φ_β = Σₘ Γ4[α, m, m+β],   φ_α(x) = Σₘ s(x-m) s(x-m-α),
#
#    T_low(E) = e₀ᵀ [1/(2c) - g(E) S]⁻¹ 1,   g[α, β] = ∫dq/2π cos(q(α-β)) Σ_channels 1/(E - 2ε(q) - 2k_y²),
#
#in units Δx = 1 (docs/03). The partition of unity gives 1ᵀS = e₀ᵀ, which has two consequences:
#
#  * the infrared divergence of g at E = -2κ² → 0 is the same for all (α, β), g = d(κ) 11ᵀ + ĝ, and
#    drops out exactly: 1/T_low = 1/t̂ - d(κ) with t̂ = e₀ᵀ[1/(2c) - ĝS]⁻¹1 finite at κ = 0;
#  * t̂ = ωᵀ[1/(2c) - B]⁻¹ω with ω = Λ^½Qᵀ1 and B = Λ^½QᵀĝQΛ^½ on the image of S = QΛQᵀ, which has
#    rank 4 only (Σ_α α²φ_α = 0): the limit c → ∞ is then regular.
#
#The scattering length follows from t̂ by matching with the continuum:
#
#  cylinder:  1/(2c_1D) = Ly/T_low - 1/(4κ) = Ly/t̂,    c_1D = 2π/(Ly ln(Ly/2πa))   (docs/02, Result 1)
#  plane:     1/T_low = ln(4e^{-2γ}/κ²a²)/8π,          ln(Δx/a) = 4π/t̂ - ln 2 + γ
################################################################################################

"""
    contact_matrix(Γ4)

S[α, β] = ∫₀¹ φ_α φ_β for the offsets α, β ∈ -w:w, with φ_α(x) = Σₘ s(x-m) s(x-m-α) the diagonal of
a pair of scaling functions α sites apart at zero total momentum. Its columns sum to e₀
(partition of unity) and its rank is 4 for D6.
"""
function contact_matrix(Γ4::AbstractArray{<:Real, 3})
    w = (size(Γ4, 1) - 1) ÷ 2
    S = zeros(2w + 1, 2w + 1)
    for α in (-w):w, β in (-w):w, m in max(-w, -w - β):min(w, w - β)
        S[α + w + 1, β + w + 1] += Γ4[α + w + 1, m + w + 1, m + β + w + 1]
    end
    return S
end

#mean over the Brillouin zone of cos(qj)/(m² + ε(q)) for j = 0..J and m > 0. The integrand is
#periodic and analytic in a strip of half-width ≈ min(m, 1): the trapezoidal rule with N points
#converges as exp(-N min(m, 1))
function bz_propagator(ε, m::Real, J::Integer)
    m >= 1.0e-5 || throw(ArgumentError("the pair energy -2κ² is too close to 0 for the quadrature (κ Δx = $m): use κ = 0"))
    N = max(256, nextpow(2, ceil(Int, 48 / min(m, 1.0))))
    g = zeros(J + 1)
    for n in 0:(N - 1)
        q = 2π * n / N
        p = 1 / (m^2 + ε(q))
        for j in 0:J
            g[j + 1] += cos(q * j) * p
        end
    end
    return g ./ N
end

#ĝ(j), j = 0..J, on a cylinder of circumference L (in units Δx = 1) with the modes |k| ≤ M, at the
#pair energy -2κ²: g(j) with its infrared part -1/(4κL) removed, which leaves a finite limit at
#κ = 0, evaluated in closed form:
#  ĝ₀(j) = [β + (1/π)∫₀^π (1 - cos qj)/ε(q) dq] / 2L
function ghat_cylinder(ε, excess, L::Real, M::Integer, κ::Real, J::Integer)
    g = zeros(J + 1)
    for k in (-M):M
        m = hypot(κ, 2π * k / L)
        if iszero(m)
            β = beta_constant(ε, excess)
            g .+= [(β + integrate(q -> (1 - cos(q * j)) / ε(q), 0, π) / π) / (2L) for j in 0:J]
        else
            g .-= bz_propagator(ε, m, J) ./ (2L)
            k == 0 && (g .+= 1 / (4 * κ * L))
        end
    end
    return g
end

#ĝ(j) on the infinite plane with continuous k_y ∈ [-Λ, Λ] (units Δx = 1), at zero energy: g(j) with
#its infrared part -(1/8π) ln(1/κ²) removed
function ghat_plane(ε, excess, Λ::Real, J::Integer)
    sqrtε(q) = sqrt(ε(q))
    I1 = integrate(q -> -excess(q) / (q * sqrtε(q) * (q + sqrtε(q))), 0, π)   #∫ (1/√ε - 1/q)
    I2 = integrate(q -> atan(sqrtε(q) / Λ) / sqrtε(q), 0, π)
    g0 = -(2 * I1 + 2 * log(2π) - 4 * I2 / π) / (8π)
    return [g0 + integrate(q -> (1 - cos(q * j)) * atan(Λ / sqrtε(q)) / sqrtε(q), 0, π) / (2π^2) for j in 0:J]
end

"""
    TwoBodyKernel(S, ĝ)

The data (ω, B) that give t̂(c) = ωᵀ[1/(2c) - B]⁻¹ω for a contact matrix `S` and the regularised
pair propagator `ĝ[1 + |α - β|]` (see the header of this file). `b` holds the eigenvalues of `B`
and `ω2` the squared components of ω on its eigenvectors, so that t̂ = Σᵢ ω2ᵢ/(1/(2c) - bᵢ).
"""
struct TwoBodyKernel
    b::Vector{Float64}
    ω2::Vector{Float64}
end
function TwoBodyKernel(S::AbstractMatrix, ĝ::AbstractVector)
    n = size(S, 1)
    F = eigen(Symmetric(S))
    keep = F.values .> 1.0e-12 * maximum(F.values)
    Q, sqrtΛ = F.vectors[:, keep], sqrt.(F.values[keep])
    G = [ĝ[1 + abs(α - β)] for α in 1:n, β in 1:n]
    B = eigen(Symmetric(sqrtΛ .* (Q' * G * Q) .* sqrtΛ'))
    ω = B.vectors' * (sqrtΛ .* (Q' * ones(n)))
    return TwoBodyKernel(B.values, ω .^ 2)
end

that(kernel::TwoBodyKernel, c::Real) = sum(kernel.ω2 ./ (1 / (2c) .- kernel.b))

#the coupling c > 0 at which t̂(c) = t. On the physical branch 1/(2c) > max(b, 0), t̂ decreases
#from its value at c = ∞ (the pole of the coupling) to 0, so the root is unique and bracketed
function solve_coupling(kernel::TwoBodyKernel, t::Real)
    t > 0 || throw(ArgumentError("no positive coupling gives t̂ = $t"))
    f(u) = sum(kernel.ω2 ./ (u .- kernel.b)) - t
    lo = max(maximum(kernel.b), 0.0)
    lo == 0 && f(nextfloat(0.0)) < 0 &&
        throw(ArgumentError("beyond the pole of the coupling: no bare c reaches this scattering length at this truncation"))
    hi = max(2 * lo, 1.0e-3)
    while f(hi) > 0
        hi *= 2
    end
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        f(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return 1 / (lo + hi)
end

const KERNEL_CACHE = Dict{Any, TwoBodyKernel}()

symbol_functions(wavelet::Symbol) =
    (let K = kinetic(wavelet); q -> dispersion(q; K) end, let K = kinetic(wavelet); q -> dispersion_excess(q; K) end)

function cylinder_kernel(wavelet::Symbol, r::Integer, M::Integer, Ly::Real, κ::Real)
    return get!(KERNEL_CACHE, (:cylinder, wavelet, r, M, Float64(Ly), Float64(κ))) do
        S = contact_matrix(overlaps(wavelet))
        ε, excess = symbol_functions(wavelet)
        TwoBodyKernel(S, ghat_cylinder(ε, excess, Ly * 2.0^r, M, κ * 2.0^(-r), size(S, 1) - 1))
    end
end

function plane_kernel(wavelet::Symbol, η::Real)
    return get!(KERNEL_CACHE, (:plane, wavelet, Float64(η))) do
        S = contact_matrix(overlaps(wavelet))
        ε, excess = symbol_functions(wavelet)
        TwoBodyKernel(S, ghat_plane(ε, excess, η * π, size(S, 1) - 1))
    end
end

################################################################################################
#Cylinder
################################################################################################

"""
    coupling_1d(c; r, M, Ly, wavelet=:D6, κ=0.0)

Effective 1D coupling c_1D of the k = 0 channel of the projected model H_{r,M} on the cylinder at
bare coupling `c`: the Lieb-Liniger coupling that has the same two-body T-matrix at the pair
energy -2κ² (κ → 0 by default), from the exact T-matrix of the projected contact. At M = 0 and for
Δx → 0 it is c/Ly.
"""
coupling_1d(c::Real; r::Integer, M::Integer, Ly::Real, wavelet::Symbol = :D6, κ::Real = 0.0) =
    that(cylinder_kernel(wavelet, r, M, Ly, κ), c) / (2 * Ly)

"""
    cylinder_coupling_1d(a, Ly; κ=0.0)

1D coupling of a 2D gas of scattering length `a` on a cylinder of circumference `Ly`, in the
continuum: c_1D = 2π / (Ly ln(Ly/2πa)) at κ = 0 (docs/02, Result 1), and at the pair energy -2κ²

    1/(2c_1D) = (Ly/4π) ln(Ly/2πa) + ½ Σ_{k≥1} [1/√(κ² + k_y²) - 1/k_y].
"""
function cylinder_coupling_1d(a::Real, Ly::Real; κ::Real = 0.0)
    Ly > 2π * a || throw(ArgumentError("Ly = $Ly ≤ 2πa: no repulsive zero-range gas on this cylinder"))
    inv2c = Ly / (4π) * log(Ly / (2π * a))
    if κ > 0
        ky(k) = 2π * k / Ly
        kmax = 10^5
        inv2c += sum(1 / hypot(κ, ky(k)) - 1 / ky(k) for k in 1:kmax) / 2
        inv2c -= κ^2 / (4 * ky(1)^3) / (2 * kmax^2)   #tail Σ_{k>kmax} -κ²/(2k_y³)
    end
    return 1 / (2 * inv2c)
end

"""
    calibrate(a; r, M, Ly, wavelet=:D6, recipe=:R1p, κ=0.0)

Bare coupling c of the projected model H_{r,M} for a 2D gas of scattering length `a` on a cylinder
of circumference `Ly` (docs/02):

  * `:R1`: c_M(a) = 2π / (ln(Ly/2πa) - H_M), the exact coupling of H_M at Δx = 0. Independent of r:
    the energies are upper bounds of those of H_M, monotone in r, with an error O(Δx).
  * `:first_order`: 1/c = [ln(Ly/2πa) - H_M]/2π + β (2M+1) Δx/Ly, valid only for Δx Λy ≪ 1.
  * `:R1p`: the c at which the exact two-body T-matrix of H_{r,M} at the pair energy -2κ² is that
    of the continuum, [`coupling_1d`](@ref) = [`cylinder_coupling_1d`](@ref).

Throws when no positive finite c exists (the truncation is beyond the pole of the coupling).
"""
function calibrate(a::Real; r::Integer, M::Integer, Ly::Real, wavelet::Symbol = :D6,
                   recipe::Symbol = :R1p, κ::Real = 0.0)
    a > 0 || throw(ArgumentError("the scattering length must be positive, got $a"))
    Ly > 2π * a || throw(ArgumentError("Ly = $Ly ≤ 2πa: no repulsive zero-range gas on this cylinder"))
    if recipe === :R1 || recipe === :first_order
        invc = (log(Ly / (2π * a)) - harmonic(M)) / (2π)
        recipe === :first_order && (invc += contact_beta(wavelet) * (2M + 1) * 2.0^(-r) / Ly)
        invc > 0 || throw(ArgumentError("beyond the pole of the coupling: H_M ≥ ln(Ly/2πa) at M = $M (M_max ≈ $(max_modes(Ly, a)))"))
        return 1 / invc
    elseif recipe === :R1p
        return solve_coupling(cylinder_kernel(wavelet, r, M, Ly, κ), 2 * Ly * cylinder_coupling_1d(a, Ly; κ))
    end
    throw(ArgumentError("unknown recipe $recipe (use :R1, :first_order or :R1p)"))
end

################################################################################################
#Lieb-Liniger model (M = 0): the coupling the wavelet basis really simulates
################################################################################################

"""
    effective_coupling(c; r, wavelet=:D6, κ=0.0)

Coupling of the continuum Lieb-Liniger model that has the two-body T-matrix of the wavelet
Lieb-Liniger model of bare coupling `c` at resolution `r` (`wMPS.LL_D6_minimal`), at the pair
energy -2κ². At first order it is c + β c² 2⁻ʳ: the wavelet model at fixed c converges to the
continuum only as Δx.
"""
effective_coupling(c::Real; r::Integer, wavelet::Symbol = :D6, κ::Real = 0.0) =
    coupling_1d(c; r, M = 0, Ly = 1.0, wavelet, κ)

"""
    lieb_liniger_coupling(c; r, wavelet=:D6, κ=0.0)

Bare coupling c₀(r) to give the wavelet Lieb-Liniger model at resolution `r` so that its
[`effective_coupling`](@ref) is `c`.
"""
lieb_liniger_coupling(c::Real; r::Integer, wavelet::Symbol = :D6, κ::Real = 0.0) =
    solve_coupling(cylinder_kernel(wavelet, r, 0, 1.0, κ), 2 * c)

################################################################################################
#Infinite plane with balanced cutoffs: orientation only (docs/07)
################################################################################################

"""
    plane_constant(c; η=1.0, wavelet=:D6)

C_η(c) = ln(Δx/a) - 2π/c for the mixed basis on the infinite plane, with scaling functions of
spacing Δx in x and continuous transverse momenta |k_y| ≤ Λy = ηπ/Δx. It tends to a constant for
c → 0 (0.948 for D6 at η = 1) and decreases with c.
"""
plane_constant(c::Real; η::Real = 1.0, wavelet::Symbol = :D6) =
    4π / that(plane_kernel(wavelet, η), c) - log(2) + EULER_GAMMA - 2π / c

"""
    plane_scattering_length(c; η=1.0, wavelet=:D6)

Scattering length a, in units of Δx, of the projected contact of bare coupling `c` on the infinite
plane (see [`plane_constant`](@ref)).
"""
plane_scattering_length(c::Real; η::Real = 1.0, wavelet::Symbol = :D6) =
    exp(-2π / c - plane_constant(c; η, wavelet))
