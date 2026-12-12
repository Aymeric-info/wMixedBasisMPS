################################################################################################
#Parameters of the interacting gas: the scattering length a is the input, the coupling c an output
################################################################################################

const EULER_GAMMA = Base.MathConstants.eulergamma

"""
    lattice_spacing(cyl)

Δx = 2⁻ʳ, the spacing of the scaling functions along x.
"""
lattice_spacing(cyl::Cylinder) = 2.0^(-cyl.r)

"""
    cutoffs(cyl)

Momentum cutoffs of the mixed basis: `(; Λx, Λy, η)` with Λx = π/Δx, Λy = 2π(M + ½)/Ly and the
anisotropy η = Λy/Λx = (2M+1)Δx/Ly.
"""
function cutoffs(cyl::Cylinder)
    Λx = π / lattice_spacing(cyl)
    Λy = 2π * (cyl.M + 0.5) / cyl.Ly
    return (; Λx, Λy, η = Λy / Λx)
end

"""
    harmonic(M)

Harmonic number H_M = Σ_{j=1}^M 1/j: each closed pair of transverse channels ±k adds 1/(4π k) to
the inverse T-matrix of the cylinder (docs/02).
"""
harmonic(M::Integer) = sum(1 / j for j in 1:M; init = 0.0)

"""
    max_modes(Ly, a)

M_max = e^{-γ} Ly/(2πa) ≈ 0.09 Ly/a, the scale of the transverse cutoff at which the bare coupling
of a gas of scattering length `a` diverges (docs/02). The pole of the coupling c_M(a) itself is
at H_M = ln(Ly/2πa), i.e. M + ½ ≈ M_max.
"""
max_modes(Ly::Real, a::Real) = exp(-EULER_GAMMA) * Ly / (2π * a)

"""
    BoseGas(cyl; μ, a, wavelet=:D6, recipe=:R1p, κ=0.0)
    BoseGas(cyl; μ, c, wavelet=:D6)

The 2D Bose gas with contact repulsion on the cylinder `cyl`, in units ħ = 2m = 1,

    H = ∫d²x [∇ψ⁺·∇ψ + c ψ⁺ψ⁺ψψ - μ ψ⁺ψ],

where c ψ⁺ψ⁺ψψ is the two-body potential 2c δ. The model is defined by the 2D scattering length
`a`: the bare coupling `c` is computed by [`calibrate`](@ref) for the truncation (r, M, Ly) of
`cyl` with the given `recipe` (`:R1`, `:first_order` or `:R1p`, matched at the pair energy -2κ²),
and has to be recomputed whenever the truncation changes ([`recalibrate`](@ref)). The second form
fixes the bare coupling instead (`recipe = :fixed`, `a = NaN`): it has no continuum limit in 2D
and is only meant for tests and for the ablation that shows the drift.

Fields: `cyl`, `μ`, `a`, `c`, `wavelet`, `recipe`, `κ`.
"""
struct BoseGas
    cyl::Cylinder
    μ::Float64
    a::Float64
    c::Float64
    wavelet::Symbol
    recipe::Symbol
    κ::Float64
end
function BoseGas(cyl::Cylinder; μ::Real, a::Union{Real, Nothing} = nothing, c::Union{Real, Nothing} = nothing,
                 wavelet::Symbol = :D6, recipe::Symbol = :R1p, κ::Real = 0.0)
    isnothing(a) == isnothing(c) && throw(ArgumentError("give either the scattering length a or the bare coupling c"))
    if isnothing(a)
        c > 0 && isfinite(c) || throw(ArgumentError("the bare coupling must be positive and finite, got $c"))
        return BoseGas(cyl, μ, NaN, c, wavelet, :fixed, 0.0)
    end
    cal = calibrate(a; cyl.r, cyl.M, cyl.Ly, wavelet, recipe, κ)
    gas = BoseGas(cyl, μ, a, cal, wavelet, recipe, κ)
    check_window(gas)
    return gas
end

"""
    recalibrate(gas, cyl)

The same gas (μ, a, wavelet, recipe) on another truncation `cyl`, with its coupling recomputed. A
gas at fixed bare coupling keeps it.
"""
recalibrate(gas::BoseGas, cyl::Cylinder) =
    gas.recipe === :fixed ? BoseGas(cyl; gas.μ, gas.c, gas.wavelet) :
    BoseGas(cyl; gas.μ, gas.a, gas.wavelet, gas.recipe, gas.κ)

"""
    check_window(gas)

Validity window of the zero-range effective theory (docs/02): throws if the scattering length is
not resolved as a low-energy parameter, a > 0.3 Δx, or if M reaches the pole H_M = ln(Ly/2πa); warns if the
healing length ξ = 1/√μ is not resolved, Δx > ξ/4. Returns `gas`.
"""
function check_window(gas::BoseGas)
    cyl, Δx = gas.cyl, lattice_spacing(gas.cyl)
    gas.recipe === :fixed && return gas
    gas.a > 0 || throw(ArgumentError("the scattering length must be positive, got $(gas.a)"))
    gas.a <= 0.3 * Δx ||
        throw(ArgumentError("a = $(gas.a) > 0.3 Δx = $(0.3 * Δx): the contact is not a low-energy description at this resolution"))
    harmonic(cyl.M) < log(cyl.Ly / (2π * gas.a)) ||
        throw(ArgumentError("M = $(cyl.M) is beyond the pole of the coupling, H_M = ln(Ly/2πa) (M_max ≈ $(max_modes(cyl.Ly, gas.a)))"))
    gas.c > 0 && isfinite(gas.c) || throw(ArgumentError("calibration gave the coupling c = $(gas.c)"))
    gas.μ <= 0 || Δx <= 1 / (4 * sqrt(gas.μ)) || @warn "Δx = $Δx is coarser than ξ/4 = $(1 / (4 * sqrt(gas.μ)))"
    return gas
end

"""
    lieb_liniger_parameters(gas)

At M = 0 the projected gas is the wavelet Lieb-Liniger model of wMPS: returns the keywords
`(; μ, c, r, cutoff)` to pass to `wMPS.LL_D6_minimal`, with the 1D coupling c/Ly.
"""
function lieb_liniger_parameters(gas::BoseGas)
    gas.cyl.M == 0 || throw(ArgumentError("the gas is a Lieb-Liniger model only at M = 0"))
    return (; gas.μ, c = gas.c / gas.cyl.Ly, r = gas.cyl.r, cutoff = gas.cyl.d0 - 1)
end
