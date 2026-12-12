################################################################################################
#Observables of a state on the cylinder
################################################################################################

"""
    site_operator(symmetry, k, d, p, q; α=0.0)

The operator (a⁺)ᵖ aᑫ of a site of transverse mode `k` with `d` Fock states, on its physical space
[`mode_space`](@ref), in the basis shifted by `α` for k = 0 (see [`local_operators`](@ref)). It
must be neutral for `symmetry`: p = q, or k = 0 with the K_y symmetry.
"""
function site_operator(symmetry::Type{<:Sector}, k::Integer, d::Integer, p::Integer, q::Integer; α::Real = 0.0)
    P = mode_space(symmetry, k, d)
    fock = fock_positions(symmetry, k, d)
    mat = zeros(d, d)
    mat[fock, fock] = only(local_operators(d, [(p, q)]; α = k == 0 ? α : 0.0))
    return TensorMap(mat, P ← P)
end

"""
    number_operator(symmetry, k, d; α=0.0)

The occupation a⁺a of a site of transverse mode `k` (see [`site_operator`](@ref)).
"""
number_operator(symmetry::Type{<:Sector}, k::Integer, d::Integer; α::Real = 0.0) =
    site_operator(symmetry, k, d, 1, 1; α)

"""
    occupations(ψ, cyl; α=0.0)

Occupation ⟨a⁺a⟩ of every site of `ψ`, an infinite MPS with one slice of `cyl` as unit cell or a
finite MPS on a whole number of slices, with any of the symmetries of [`mode_space`](@ref). `α` is
the shift of the Fock basis of the k = 0 sites, if any.
"""
function occupations(ψ::Union{InfiniteMPS, FiniteMPS}, cyl::Cylinder; α::Real = 0.0)
    W, ks = cellsize(cyl), modes(cyl)
    return map(1:length(ψ)) do i
        k = ks[mod1(i, W)]
        real(expectation_value(ψ, i => number_operator(sectortype(ψ), k, localdim(cyl, k); α)))
    end
end

"""
    occupations(ψ)

Occupation ⟨a⁺a⟩ of every site of the unit cell of `ψ`, for the symmetries whose dense basis is
the Fock basis (`Trivial` and `U1Irrep`), without shift.
"""
function occupations(ψ::InfiniteMPS)
    return map(1:length(ψ)) do i
        P = physicalspace(ψ, i)
        number = TensorMap(diagm(0.0:(dim(P) - 1)), P ← P)
        return real(expectation_value(ψ, i => number))
    end
end

"""
    condensate_amplitude(ψ, cyl; α=0.0)

⟨a_{n,0}⟩, the order parameter of a state that breaks the particle number (K_y or no symmetry).
It drifts as ξ_χ^{-1/4K} with the bond dimension and must not be extrapolated (docs/08).
"""
function condensate_amplitude(ψ::InfiniteMPS, cyl::Cylinder; α::Real = 0.0)
    sectortype(ψ) === NKy && return 0.0
    return real(expectation_value(ψ, 1 => site_operator(sectortype(ψ), 0, cyl.d0, 0, 1; α)))
end

"""
    g1(ψ, cyl, smax; α=0.0)

One-body correlations of the k = 0 mode, ⟨a⁺_{n,0} a_{n+s,0}⟩ for s = 1..smax slices, of a state
with K_y or no symmetry.
"""
function g1(ψ::InfiniteMPS, cyl::Cylinder, smax::Integer; α::Real = 0.0)
    W = cellsize(cyl)
    a = site_operator(sectortype(ψ), 0, cyl.d0, 0, 1; α)
    adag = copy(a')
    #a⁺ on the centre site, then the transfer matrix of the right-canonical tensors
    AC = ψ.AC[1]
    @tensor ρ[-1; -2] := AC[1 2; -2] * conj(AC[1 3; -1]) * adag[3; 2]
    values = Float64[]
    for site in 2:(1 + W * smax)
        AR = ψ.AR[site]
        if mod1(site, W) == 1
            @tensor v = ρ[1; 2] * AR[2 3; 4] * a[5; 3] * conj(AR[1 5; 4])
            push!(values, real(v))
        end
        @tensor ρ[-1; -2] := ρ[1; 2] * AR[2 3; -2] * conj(AR[1 3; -1])
    end
    return values
end

"""
    momentum_weights(ψ, bond=length(ψ))

Weights P(K_A) of the sectors of transverse momentum of the Schmidt decomposition across the bond
to the right of site `bond` (by default the cut between two slices), as a dictionary K_A ↦ weight.
The charges of the virtual states of an infinite MPS are only defined up to a common shift (a
state can converge with all of them moved by one unit), so K_A is counted from the sector of
largest weight. In the ground state P(K_A) = P(-K_A) (docs/08). Without symmetry the only key is 0.
"""
function momentum_weights(ψ::InfiniteMPS, bond::Integer = length(ψ))
    weights = Dict{Int, Float64}()
    for (c, s) in pairs(entanglement_spectrum(ψ, bond))
        K = c isa U1Irrep ? Int(c.charge) : c isa NKy ? Int(c.sectors[2].charge) : 0
        weights[K] = get(weights, K, 0.0) + sum(abs2, s)
    end
    centre = argmax(weights)
    return Dict(K - centre => w for (K, w) in weights)
end

"""
    measure(ψ, H, envs, gas; α=0.0)

The observables of docs/06 (E10) for an infinite MPS `ψ` of the gas `gas`, as a named tuple:

  * `E`: energy of one slice of `H`, and `Ω = E/Ly` the grand potential per unit area;
  * `n`: density Σ_k ⟨a⁺a⟩/(Ly Δx), and `occ`, the occupation of each site of the cell;
  * `a0 = ⟨a_{n,0}⟩` and the condensate density `n0 = a0²/(Ly Δx)`;
  * `S`: entanglement entropy of each bond of the cell, the last one between two slices;
  * `ξ`: correlation length in units of length, and `χ`, the dimension of each bond;
  * `PK`: weights of the K_y sectors across the cut between slices, and `K2 = ⟨K_A²⟩`.
"""
function measure(ψ::InfiniteMPS, H, envs, gas::BoseGas; α::Real = 0.0)
    cyl = gas.cyl
    W, Δx = cellsize(cyl), lattice_spacing(cyl)
    E = real(expectation_value(ψ, H, envs))
    occ = occupations(ψ, cyl; α)
    a0 = condensate_amplitude(ψ, cyl; α)
    PK = momentum_weights(ψ)
    χ = [dim(left_virtualspace(ψ, mod1(i + 1, W))) for i in 1:W]
    ξ = all(==(1), χ) ? 0.0 : correlation_length(ψ) * Δx     #a product state has no subleading eigenvalue
    return (; E, Ω = E / cyl.Ly, n = sum(occ) / (cyl.Ly * Δx), occ, a0, n0 = a0^2 / (cyl.Ly * Δx),
            S = [real(entropy(ψ, i)) for i in 1:W], ξ, χ, PK,
            K2 = sum(K^2 * p for (K, p) in PK))
end
