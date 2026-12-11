################################################################################################
#Quadratic toy model on the cylinder: exactly solvable at every truncation
################################################################################################

const QUAD_DOC = """
The quadratic model of `wMPS.quad_model` on the cylinder,

    H = ∫d²x [∇ψ⁺·∇ψ + μ ψ⁺ψ + λ(ψψ + ψ⁺ψ⁺)],

projected on the mixed basis (D6 scaling functions in x, plane waves in y) and multiplied by 2ʳ,
as all the Hamiltonians of wMPS:

    H = 2³ʳ Σₙₘₖ Kₘ₋ₙ a⁺ₙₖ aₘₖ + 2ʳ Σₙₖ (k_y² + μ) a⁺ₙₖ aₙₖ + 2ʳλ Σₙₖ (aₙₖ aₙ₋ₖ + a⁺ₙₖ a⁺ₙ₋ₖ),

with k_y = 2πk/Ly and the sums over |k| ≤ M. The pairing does not conserve the particle number
but conserves the transverse momentum K_y. The model is stable for μ > 2|λ|, which the constructors
require: otherwise the energy is unbounded below and only the Fock truncation holds it. At M = 0 it is
`wMPS.quad_model` with the same (μ, λ, r) and `cutoff = d0 - 1`. Energies are per slice, i.e. per
unit length of cylinder: divide by Ly for an energy per unit area.
"""

check_stable(μ, λ) =
    μ > 2 * abs(λ) || throw(ArgumentError("the quadratic model is unstable unless μ > 2|λ|"))

"""
    quad_jordan(cyl; μ, λ, K=wMPS.K6)

Jordan form matrices `Ws` and level charges `qs` of the quadratic model, as [`jordan_mpo`](@ref)
takes them. With R = length(K) - 1 the range of the hopping, the levels are

  * 1, "not started", and the last one, "done";
  * 2R per site j of the cell: a⁺ (resp. a) was emitted on a site of mode k_j, and the partner
    a (resp. a⁺) comes g = 1..R slices further. The level passes with the identity over the
    sites of the other modes, and at the next site of mode k_j it either closes, with the
    hopping 2³ʳ K[1+g], or moves on to g+1;
  * 2 for the pairing (when M > 0): a_k (resp. a⁺_k) was emitted on the site +k, and a₋ₖ
    (resp. a⁺₋ₖ) follows on the next site. They are free again after each pair, so all the
    pairs share them.

$QUAD_DOC
"""
function quad_jordan(cyl::Cylinder; μ, λ, K::AbstractVector = wMPS.K6)
    check_stable(μ, λ)
    W, ks, r = cellsize(cyl), modes(cyl), cyl.r
    R = length(K) - 1
    nl = 2 + 2R * W + (cyl.M > 0 ? 2 : 0)
    carry(j, created, g) = 1 + 2R * (j - 1) + (created ? 0 : R) + g
    pair(created) = nl - (created ? 1 : 2)

    Ws = map(1:W) do i
        k = ks[i]
        _, ops, index = wMPS.boson_alphabet(Float64, localdim(cyl, k) - 1, 2, 2)
        a⁺, a, n = ops[index[(1, 0)]], ops[index[(0, 1)]], ops[index[(1, 1)]]

        Wi = Matrix{Union{Missing, Float64, Matrix{Float64}}}(missing, nl, nl)
        Wi[1, 1] = Wi[nl, nl] = 1.0
        onsite = (2.0^(3r) * K[1] + 2.0^r * (ky(cyl, k)^2 + μ)) * n
        k == 0 && (onsite += 2.0^r * λ * (ops[index[(0, 2)]] + ops[index[(2, 0)]]))
        Wi[1, nl] = onsite

        for (created, first, second) in ((true, a⁺, a), (false, a, a⁺))
            Wi[1, carry(i, created, 1)] = first
            for g in 1:R
                Wi[carry(i, created, g), nl] = 2.0^(3r) * K[1 + g] * second
                g < R && (Wi[carry(i, created, g), carry(i, created, g + 1)] = 1.0)
                for j in 1:W
                    j == i || (Wi[carry(j, created, g), carry(j, created, g)] = 1.0)
                end
            end
            #the two orders a_k a₋ₖ and a₋ₖ a_k of the sum over k give the factor 2
            k > 0 && (Wi[1, pair(created)] = first)
            k < 0 && (Wi[pair(created), nl] = 2 * 2.0^r * λ * first)
        end
        return Wi
    end

    #a level holding a⁺_k has K_y charge +k, one holding a_k has -k
    qs = map(1:W) do i
        q = zeros(Int, nl)
        for j in 1:W, g in 1:R
            q[carry(j, true, g)] = ks[j]
            q[carry(j, false, g)] = -ks[j]
        end
        if ks[i] < 0
            q[pair(true)] = -ks[i]
            q[pair(false)] = ks[i]
        end
        return q
    end
    return Ws, qs
end

"""
    quad_cylinder(symmetry=U1Irrep, cyl; μ, λ, K=wMPS.K6)

MPO (Float64, cell of W = 2M+1 sites) of the quadratic model on the cylinder `cyl`, with the K_y
symmetry (`U1Irrep`, see [`mode_space`](@ref)) or without symmetry (`Trivial`). Its bond dimension
is 8W + 4 for D6 (8W + 2 at M = 0).

$QUAD_DOC
"""
function quad_cylinder(symmetry::Type{<:Sector}, cyl::Cylinder; kwargs...)
    Ws, qs = quad_jordan(cyl; kwargs...)
    return jordan_mpo(physical_spaces(cyl, symmetry), Ws, qs)
end
quad_cylinder(cyl::Cylinder; kwargs...) = quad_cylinder(U1Irrep, cyl; kwargs...)

################################################################################################
#Exact solution (Bogoliubov), without Fock truncation
################################################################################################

"""
    dispersion(θ; K=wMPS.K6)

Symbol ε(θ) = K₀ + 2 Σₛ Kₛ cos(sθ) of the kinetic matrix, in units Δx = 1: ε(θ) = θ² + O(θ⁶) for D6.
It is evaluated as -4 Σₛ Kₛ sin²(sθ/2), the same thing since Σ K = 0, which does not cancel at
small θ (the cancellation would be amplified by 4ʳ).
"""
dispersion(θ::Real; K::AbstractVector = wMPS.K6) =
    -4 * sum(K[1 + s] * sin(s * θ / 2)^2 for s in 1:(length(K) - 1))

#mean over the Brillouin zone and sum over k of f(A, E), where a mode (θ, k) of the model has
#the Hamiltonian A a⁺a + λ(aa + a⁺a⁺) summed over ±(θ, k), hence the energy E = √(A² - 4λ²).
#The integrand is periodic and analytic, so the trapezoidal rule with N points converges as
#exp(-N/ξ), with ξ ≈ 2ʳ/√(μ - 2|λ|) the correlation length in slices: N follows ξ.
function quad_bz_mean(f, cyl::Cylinder, ks; μ, λ, K::AbstractVector = wMPS.K6)
    check_stable(μ, λ)
    N = max(2^10, nextpow(2, 40 * 2.0^cyl.r / sqrt(μ - 2 * abs(λ))))
    total = sum(Iterators.product(ks, 1:N)) do (k, j)
        A = 4.0^cyl.r * dispersion(2π * j / N; K) + ky(cyl, k)^2 + μ
        return f(A, sqrt(A^2 - 4 * λ^2))
    end
    return total / N
end

"""
    quad_energy(cyl; μ, λ, K=wMPS.K6)

Exact ground state energy per slice of the quadratic model (see [`quad_cylinder`](@ref)) without
Fock truncation,

    e = 2ʳ · ½ Σ_{|k|≤M} ∫dθ/2π (E_k - A_k),   A_k = 4ʳ ε(θ) + k_y² + μ,   E_k = √(A_k² - 4λ²).

The MPO of `quad_cylinder` is the projection of the model on d0 and dk Fock states, so its ground
state energy lies above this value and converges to it as d0 and dk grow.
"""
quad_energy(cyl::Cylinder; μ, λ, kwargs...) =
    quad_bz_mean((A, E) -> -2.0^(cyl.r + 1) * λ^2 / (A + E), cyl, -cyl.M:cyl.M; μ, λ, kwargs...)

"""
    quad_occupation(cyl, k; μ, λ, K=wMPS.K6)

Exact occupation ⟨a⁺ₙₖ aₙₖ⟩ of a site of transverse mode `k` in the ground state of the quadratic
model without Fock truncation: the mean over θ of (A_k/E_k - 1)/2.
"""
function quad_occupation(cyl::Cylinder, k::Integer; μ, λ, kwargs...)
    abs(k) <= cyl.M || throw(ArgumentError("the cylinder has no mode k = $k (M = $(cyl.M))"))
    return quad_bz_mean((A, E) -> 2 * λ^2 / (E * (A + E)), cyl, (k,); μ, λ, kwargs...)
end
