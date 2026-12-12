################################################################################################
#MPO of the interacting gas, from the slice-graded automaton
################################################################################################

"""
    NKy

Symmetry sector `U1Irrep ⊠ U1Irrep` of the particle number N and the transverse momentum K_y (in
units of 2π/Ly): a site of mode k with m bosons carries (m, m·k). The default symmetry, `U1Irrep`,
keeps K_y only and lets the MPS break the particle number (docs/04); `NKy` is for finite
cylinders at fixed N and for tests.
"""
const NKy = typeof(U1Irrep(0) ⊠ U1Irrep(0))

mode_space(::Type{NKy}, k::Integer, d::Integer) =
    Vect[NKy]((U1Irrep(m) ⊠ U1Irrep(m * k)) => 1 for m in 0:(d - 1))

#sector of a state of charges q = (ΔN, ΔK_y)
charge_sector(::Type{Trivial}, q::NTuple{2, Int}) = Trivial()
charge_sector(::Type{U1Irrep}, q::NTuple{2, Int}) = U1Irrep(q[2])
charge_sector(::Type{NKy}, q::NTuple{2, Int}) = U1Irrep(q[1]) ⊠ U1Irrep(q[2])

unit_space(::Type{Trivial}) = ℂ^1
unit_space(symmetry::Type{<:Sector}) = Vect[symmetry](one(symmetry) => 1)

#the space spanned by states of given charges, and the position of each of them in its dense
#basis. Without any state, a neutral one that nothing reaches stands in: MPSKit needs the same
#levels on every bond
function charged_space(symmetry::Type{<:Sector}, charges::AbstractVector{NTuple{2, Int}})
    isempty(charges) && return unit_space(symmetry), Int[]
    symmetry === Trivial && return ℂ^length(charges), collect(1:length(charges))
    sectors = [charge_sector(symmetry, q) for q in charges]
    V = Vect[symmetry](c => count(==(c), sectors) for c in unique(sectors))
    seen = Dict{eltype(sectors), Int}()
    position = map(sectors) do c
        seen[c] = get(seen, c, 0) + 1
        axes(V, c)[seen[c]]
    end
    return V, position
end

#Fock state m (from 0) of a site of mode k ↦ its position in the dense basis of the physical space
fock_positions(symmetry::Type{<:Sector}, k::Integer, d::Integer) =
    charged_space(symmetry, [(m, m * k) for m in 0:(d - 1)])[2]

"""
    local_operators(d, labels; α=0.0)

Matrices of the normal-ordered operators (a⁺)ᵖ aᑫ of `labels` on `d` Fock states. With a shift
`α` the Fock states are those of b = a - α, and the operators are (b⁺ + α)ᵖ (b + α)ᑫ with the
truncated matrix of b and the creators on the left: this is the exact compression of the
displaced operator on the first `d` states of b, so the method stays variational (docs/04).
Building n(n-1) from the truncated number matrix instead would underestimate the repulsion.
"""
function local_operators(d::Integer, labels::AbstractVector{NTuple{2, Int}}; α::Real = 0.0)
    b = diagm(1 => sqrt.(1.0:(d - 1))) + α * I
    return [Matrix(b')^p * b^q for (p, q) in labels]
end

"""
    automaton_mpo(symmetry, cyl, automaton, labels; nslices=nothing, α=0.0)

MPO (Float64) of a [`SliceAutomaton`](@ref) on the cylinder `cyl`, whose local dimensions fix the
truncated matrices of the alphabet `labels` of normal-ordered operators (a⁺)ᵖ aᑫ: an
`InfiniteMPOHamiltonian` with one slice as unit cell, or, with `nslices`, a
`FiniteMPOHamiltonian` on that many slices, which keeps exactly the terms that fit inside.

There is one virtual level per slice grade, plus "not started" and "done", and its space holds
all the states of the grade with their K_y (or (N, K_y)) charges. `symmetry` is `U1Irrep` (K_y),
[`NKy`](@ref) or `Trivial`.

`α` shifts the Fock basis of the k = 0 sites, a = α + b (see [`local_operators`](@ref)): the MPS
then only carries the fluctuations around a condensate of amplitude α. The bond dimension is
unchanged, but the MPO no longer conserves the particle number, which excludes `NKy`.
"""
function automaton_mpo(symmetry::Type{<:Sector}, cyl::Cylinder, aut::SliceAutomaton,
                       labels::AbstractVector{NTuple{2, Int}}; nslices::Union{Nothing, Integer} = nothing,
                       α::Real = 0.0)
    W, R = aut.W, aut.R
    W == cellsize(cyl) || throw(ArgumentError("the automaton has a cell of $W sites, the cylinder of $(cellsize(cyl))"))
    iszero(α) || symmetry !== NKy || throw(ArgumentError("a shifted basis does not conserve the particle number"))
    ks = modes(cyl)
    Ps = [mode_space(symmetry, k, localdim(cyl, k)) for k in ks]
    S = eltype(Ps)
    unit = unit_space(symmetry)
    nl = R + 3

    #spaces and state positions of the levels g = 0..R on the bond after each site of the cell
    graded = [[charged_space(symmetry, aut.charges[b][g + 1]) for g in 0:R] for b in 1:W]
    bondspace(b) = SumSpace(S[unit; [V for (V, _) in graded[b]]; unit])
    positions(b, g) = graded[b][g + 1][2]

    #Σ_o coeff[o, α, β] O_o as an MPO entry between the states α (left) and β (right)
    function entry(j, coeff::AbstractArray{Float64, 3}, Vin, posin, Vout, posout)
        d = localdim(cyl, ks[j])
        ops = local_operators(d, labels; α = ks[j] == 0 ? α : 0.0)
        fock = fock_positions(symmetry, ks[j], d)
        arr = zeros(dim(Vin), d, d, dim(Vout))
        for o in eachindex(labels), (i, a) in enumerate(posin), (j′, b) in enumerate(posout)
            γ = coeff[o, i, j′]
            iszero(γ) || (@views arr[a, fock, fock, b] .+= γ .* ops[o])
        end
        return TensorMap(arr, Vin ⊗ Ps[j] ← Ps[j] ⊗ Vout)
    end
    nonzero(x) = !isempty(x) && !iszero(norm(x))

    function site_tensor(j, first::Bool, last::Bool)
        bleft = mod1(j - 1, W)
        Vl = first ? SumSpace(S[unit]) : bondspace(bleft)
        Vr = last ? SumSpace(S[unit]) : bondspace(j)
        T = jordanmpotensortype(S, Float64)(undef, Vl ⊗ Ps[j] ← Ps[j] ⊗ Vr)
        function set!(α, β, t)
            (first && α != 1) && return
            (last && β != nl) && return
            I = CartesianIndex(α, 1, 1, last ? 1 : β)
            T[I] = t isa Number ? BraidingTensor{Float64}(eachspace(T)[I]) : t
            return
        end
        set!(1, 1, 1.0)
        set!(nl, nl, 1.0)
        nonzero(aut.D[j]) && set!(1, nl, entry(j, reshape(aut.D[j], :, 1, 1), unit, [1], unit, [1]))
        C = aut.C[j]
        nonzero(C) && set!(1, 2, entry(j, reshape(C, size(C, 1), 1, :), unit, [1], graded[j][1][1], positions(j, 0)))
        for (i, (A, B)) in enumerate(zip(aut.A[j], aut.B[j]))
            gin = i - 1
            gout = j == 1 ? gin + 1 : gin
            Vin, posin = graded[bleft][gin + 1]
            nonzero(A) && set!(2 + gin, 2 + gout, entry(j, A, Vin, posin, graded[j][gout + 1][1], positions(j, gout)))
            nonzero(B) && set!(2 + gin, nl, entry(j, reshape(B, size(B, 1), :, 1), Vin, posin, unit, [1]))
        end
        return T
    end

    isnothing(nslices) && return InfiniteMPOHamiltonian([site_tensor(j, false, false) for j in 1:W])
    L = nslices * W
    L > 1 || throw(ArgumentError("a finite cylinder needs at least two sites"))
    return FiniteMPOHamiltonian([site_tensor(mod1(i, W), i == 1, i == L) for i in 1:L])
end

"""
    term_mpo(symmetry, cyl, terms; nslices=nothing, α=0.0, rtol=1e-8, maxresidual=1e-12)

Certified MPO of a [`TermList`](@ref): the slice-graded automaton ([`slice_automaton`](@ref)) as an
MPO ([`automaton_mpo`](@ref)), after checking that it reproduces every monomial of `terms` with a
relative error below `maxresidual` ([`automaton_residual`](@ref)) and that every prefix lies in the
span of its states to the same accuracy. Throws otherwise.
"""
function term_mpo(symmetry::Type{<:Sector}, cyl::Cylinder, terms::TermList;
                  nslices::Union{Nothing, Integer} = nothing, α::Real = 0.0, rtol::Real = 1.0e-8,
                  maxresidual::Real = 1.0e-12)
    aut = slice_automaton(terms; rtol)
    residual = max(automaton_residual(aut, terms), aut.span)
    residual <= maxresidual ||
        error("the MPO is not certified: residual $residual > $maxresidual (kept $(aut.kept), dropped $(aut.dropped))")
    return automaton_mpo(symmetry, cyl, aut, terms.labels; nslices, α)
end

"""
    bose_cylinder(symmetry=U1Irrep, gas; nslices=nothing, θ=0.0, α=0.0)

Certified MPO (Float64) of the Bose gas `gas` on its cylinder, times 2ʳ as all the Hamiltonians of
wMPS: the energy of one slice is an energy per unit length of cylinder, and dividing it by Ly gives
Ω/A. The unit cell is one slice of W = 2M+1 sites; with `nslices` the MPO is that of a finite
cylinder with open ends. `symmetry` is `U1Irrep` (K_y conserved, particle number free),
[`NKy`](@ref) or `Trivial`. `θ` twists the boundary condition in y (see [`cylinder_terms`](@ref)),
and `α` shifts the Fock basis of the k = 0 sites (see [`automaton_mpo`](@ref)).

The bond dimension is 45 + 128M between two slices for D6 (see [`bond_dimensions`](@ref)).
"""
bose_cylinder(symmetry::Type{<:Sector}, gas::BoseGas; nslices = nothing, θ::Real = 0.0, kwargs...) =
    term_mpo(symmetry, gas.cyl, cylinder_terms(gas; θ); nslices, kwargs...)
bose_cylinder(gas::BoseGas; kwargs...) = bose_cylinder(U1Irrep, gas; kwargs...)
