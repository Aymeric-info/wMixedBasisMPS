################################################################################################
#Term list of the projected Hamiltonian H_{r,M} on the cylinder
################################################################################################

"""
    TermList

Window term list of a Hamiltonian that is invariant under translations by one slice. A window is
R+1 consecutive slices of W sites, and `coeffs` maps a string `s` of (R+1)W alphabet indices, one
per site of the window, to the coefficient of

    Σ_n  O_{s[1]}(Wn + 1) O_{s[2]}(Wn + 2) ⋯ O_{s[(R+1)W]}(Wn + (R+1)W).

The alphabet is the same on every site: `labels[o] = (p, q)` stands for the normal-ordered
`(a⁺)ᵖ aᑫ`, with the identity first. Every string is anchored on its leftmost slice (at least one
operator in the first W sites), which is what the slice-graded automaton needs. `ks[j]` is the
transverse mode of the j-th site of a slice, and `ncontributions` counts the monomials that were
summed into `coeffs` (several of them can give the same string).
"""
struct TermList
    coeffs::Dict{Vector{Int}, Float64}
    W::Int
    R::Int
    labels::Vector{NTuple{2, Int}}
    ks::Vector{Int}
    ncontributions::Int
end

Base.length(terms::TermList) = length(terms.coeffs)

#change (ΔN, ΔK_y) of the particle number and of the transverse momentum by the operator o on
#the site at position `pos` of the window
function operator_charge(terms::TermList, o::Integer, pos::Integer)
    p, q = terms.labels[o]
    return (p - q, (p - q) * terms.ks[mod1(pos, terms.W)])
end

"""
    cylinder_terms(cyl; μ, c, wavelet=:D6, θ=0.0, onebody=nothing)

[`TermList`](@ref) of the Bose gas on the cylinder projected on the mixed basis, times 2ʳ (docs/01):

    H = 2³ʳ Σ K_{m-n} a⁺ₙₖ aₘₖ + 2ʳ Σ (k_y² - μ) a⁺ₙₖ aₙₖ
      + (2²ʳ c / Ly) Σₙ Σ_{αβδ} Γ4_{αβδ} Σ_{k₁+k₂=k₃+k₄} a⁺_{n,k₁} a⁺_{n+α,k₂} a_{n+β,k₃} a_{n+δ,k₄},

with all |kᵢ| ≤ M: the transverse momentum is conserved without modulo. The quartic sum runs over
all the offsets of Γ4 and all the momenta, each monomial being anchored on its leftmost slice.
`c` is the bare coupling: get it from [`calibrate`](@ref) or pass a [`BoseGas`](@ref) instead of
`(cyl; μ, c, wavelet)`.

Hooks: a twist `θ` of the boundary condition in y, k_y → (2πk + θ)/Ly, and `onebody`, a function
k ↦ on-site energy that replaces k_y² - μ.
"""
function cylinder_terms(cyl::Cylinder; μ::Real, c::Real, wavelet::Symbol = :D6, θ::Real = 0.0,
                        onebody = nothing)
    K, Γ4 = kinetic(wavelet), overlaps(wavelet)
    W, M, r = cellsize(cyl), cyl.M, cyl.r
    w = (size(Γ4, 1) - 1) ÷ 2
    labels, _, index = wMPS.boson_alphabet(Float64, 1, 2, 2)

    #the four scaling functions of a nonzero Γ4 pairwise overlap, so that it fits in R+1 slices
    R = length(K) - 1
    for I in findall(!iszero, Γ4)
        offsets = (0, (Tuple(I) .- (w + 1))...)
        R = max(R, maximum(offsets) - minimum(offsets))
    end
    len = (R + 1) * W
    pos(slice, k) = slice * W + slot(k) + 1

    coeffs = Dict{Vector{Int}, Float64}()
    ncontributions = 0
    p, q = zeros(Int, len), zeros(Int, len)
    function add!(γ)
        s = [index[(p[i], q[i])] for i in 1:len]
        coeffs[s] = get(coeffs, s, 0.0) + γ
        ncontributions += 1
        fill!(p, 0)
        fill!(q, 0)
        return nothing
    end

    energy = isnothing(onebody) ? (k -> ((2π * k + θ) / cyl.Ly)^2 - μ) : onebody
    for k in (-M):M
        p[pos(0, k)] = q[pos(0, k)] = 1
        add!(2.0^(3r) * K[1] + 2.0^r * energy(k))
        for s in 1:(length(K) - 1)
            iszero(K[1 + s]) && continue
            p[pos(0, k)] = q[pos(s, k)] = 1
            add!(2.0^(3r) * K[1 + s])
            q[pos(0, k)] = p[pos(s, k)] = 1
            add!(2.0^(3r) * K[1 + s])
        end
    end

    g = 2.0^(2r) * c / cyl.Ly
    for I in findall(!iszero, Γ4)
        α, β, δ = Tuple(I) .- (w + 1)
        shift = min(0, α, β, δ)
        for k1 in (-M):M, k2 in (-M):M, k3 in (-M):M
            k4 = k1 + k2 - k3
            abs(k4) <= M || continue
            p[pos(-shift, k1)] += 1
            p[pos(α - shift, k2)] += 1
            q[pos(β - shift, k3)] += 1
            q[pos(δ - shift, k4)] += 1
            add!(g * Γ4[I])
        end
    end

    filter!(kv -> !iszero(kv.second), coeffs)
    return TermList(coeffs, W, R, labels, modes(cyl), ncontributions)
end
cylinder_terms(gas::BoseGas; kwargs...) = cylinder_terms(gas.cyl; gas.μ, gas.c, gas.wavelet, kwargs...)

"""
    adjoint_string(terms, s)

The window string of the Hermitian conjugate of the monomial `s`: (a⁺)ᵖ aᑫ ↦ (a⁺)ᑫ aᵖ on every site.
"""
function adjoint_string(terms::TermList, s::AbstractVector{<:Integer})
    index = Dict(l => i for (i, l) in enumerate(terms.labels))
    return [index[reverse(terms.labels[o])] for o in s]
end
