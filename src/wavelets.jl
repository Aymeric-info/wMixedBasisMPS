################################################################################################
#Wavelet data and the symbol of the kinetic matrix
################################################################################################

"""
    kinetic(wavelet)

Kinetic coefficients `K[1+s] = Kₙ,ₙ₊ₛ` of the Daubechies scaling functions `:D6` or `:D8`, from wMPS.
"""
function kinetic(wavelet::Symbol)
    wavelet === :D6 && return wMPS.K6
    wavelet === :D8 && return vec(wMPS.K8)
    throw(ArgumentError("unknown wavelet $wavelet (use :D6 or :D8)"))
end

"""
    overlaps(wavelet)

Four-point overlaps Γ4 of the scaling functions `:D6` or `:D8`, from wMPS, indexed by the offsets
-w:w of the last three functions with respect to the first: `Γ4[a+w+1, b+w+1, c+w+1]`.
"""
function overlaps(wavelet::Symbol)
    wavelet === :D6 && return wMPS.Γ4_D6
    wavelet === :D8 && return wMPS.Γ4_D8
    throw(ArgumentError("unknown wavelet $wavelet (use :D6 or :D8)"))
end

"""
    dispersion(θ; K=wMPS.K6)

Symbol ε(θ) = K₀ + 2 Σₛ Kₛ cos(sθ) of the kinetic matrix, in units Δx = 1: ε(θ) = θ² + O(θ⁶) for D6.
It is evaluated as -4 Σₛ Kₛ sin²(sθ/2), the same thing since Σ K = 0, which does not cancel at
small θ (the cancellation would be amplified by 4ʳ).
"""
dispersion(θ::Real; K::AbstractVector = wMPS.K6) =
    -4 * sum(K[1 + s] * sin(s * θ / 2)^2 for s in 1:(length(K) - 1))

"""
    dispersion_excess(θ; K=wMPS.K6)

ε(θ) - θ² ≥ 0, which is O(θ⁶) for D6 and O(θ⁸) for D8. Below θ = 0.3 the difference of the two
terms loses all its digits, and the Taylor series of ε is summed instead, without its θ² term:
Σₛ s² Kₛ = -1 is taken as exact.
"""
function dispersion_excess(θ::Real; K::AbstractVector = wMPS.K6)
    abs(θ) >= 0.3 && return dispersion(θ; K) - θ^2
    total, power, fact = 0.0, θ^2, 2.0
    for n in 2:14
        power *= θ^2
        fact *= (2n - 1) * 2n
        total += 2 * (-1)^n * sum(K[1 + s] * float(s)^(2n) for s in 1:(length(K) - 1)) * power / fact
    end
    return total
end

"""
    gauss_legendre(n)

Nodes and weights of the Gauss-Legendre rule with `n` points on [-1, 1] (Golub-Welsch).
"""
function gauss_legendre(n::Integer)
    β = [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(n), β))
    return F.values, 2 .* F.vectors[1, :] .^ 2
end

#∫ₐᵇ f with n Gauss-Legendre points
function integrate(f, a::Real, b::Real; n::Integer = 200)
    x, w = gauss_legendre(n)
    return (b - a) / 2 * sum(w[i] * f((a + b) / 2 + (b - a) / 2 * x[i]) for i in 1:n)
end

"""
    contact_beta(wavelet=:D6)

The constant β_N = 1/π² + (1/π)∫₀^π dq [1/q² - 1/ε(q)] of the wavelet (docs/02, Result 2): at first
order the projected contact of bare coupling c is a 1D contact of coupling c + β c² Δx.
β₆ = 0.17381, β₈ = 0.1298, and no Galerkin basis goes below 1/π².
"""
function contact_beta(wavelet::Symbol = :D6)
    K = kinetic(wavelet)
    return beta_constant(q -> dispersion(q; K), q -> dispersion_excess(q; K))
end

#β = 1/π² + (1/π)∫₀^π [1/q² - 1/ε(q)]dq for a dispersion ε(q) = q² + excess(q)
beta_constant(ε, excess) = 1 / π^2 + integrate(q -> excess(q) / (q^2 * ε(q)), 0, π) / π
