################################################################################################
#Moving a state between truncations
################################################################################################

"""
    grow_modes(ψ, cyl)

Embed the infinite MPS `ψ` of the cylinder `cyl` into the cylinder with one more pair of
transverse modes, k = ±(M+1), added in the vacuum at the end of each slice: returns `(ψ′, cyl′)`.
The embedding is exact: `ψ′` has the energy of `ψ` for the Hamiltonian of `cyl′` at the same bare
coupling. The coupling of a gas of given scattering length changes with M, so recalibrate
([`recalibrate`](@ref)) before optimising again, and give the bonds the K_y sectors of the new
modes with [`seed_sectors`](@ref): the new sites start with the virtual space of the cut between
slices, and the optimisation alone cannot open them.
"""
#site of mode k in the vacuum, transparent for the bond V
function vacuum_site(symmetry::Type{<:Sector}, V::ElementarySpace, k::Integer, d::Integer)
    arr = zeros(dim(V), d, dim(V))
    arr[:, fock_positions(symmetry, k, d)[1], :] = Matrix{Float64}(I, dim(V), dim(V))
    return TensorMap(arr, V ⊗ mode_space(symmetry, k, d) ← V)
end

function grow_modes(ψ::InfiniteMPS, cyl::Cylinder)
    W = cellsize(cyl)
    length(ψ) == W || throw(ArgumentError("the unit cell of the state must be one slice"))
    symmetry = sectortype(ψ)
    bigger = Cylinder(; cyl.Ly, M = cyl.M + 1, cyl.r, cyl.d0, cyl.dk)
    V = right_virtualspace(ψ, W)
    vacuum = [vacuum_site(symmetry, V, k, cyl.dk) for k in (cyl.M + 1, -(cyl.M + 1))]
    return InfiniteMPS([ψ.AL[1:W]..., vacuum...]), bigger
end

################################################################################################
#Refinement in x
################################################################################################

#two-mode rotation `g` of the wavelet circuit (wMPS.A1, A2, A3) on the Fock states of two sites of
#mode k; it conserves the number of bosons of the pair, hence K_y
function rotation_gate(symmetry::Type{<:Sector}, k::Integer, d::Integer, g::AbstractMatrix)
    P = mode_space(symmetry, k, d)
    pos = fock_positions(symmetry, k, d)
    arr = zeros(d, d, d, d)
    arr[pos, pos, pos, pos] = real(convert(Array, wMPS.Afock(g, d)))
    return TensorMap(arr, P ⊗ P ← P ⊗ P)
end

#Apply `gate` to the sites j and j+1 of a state given by left-isometric tensors `AL` and by the
#matrix `C[i]` of the bond to the right of each site i; without gate, exchange the two sites.
#The split is truncated on the Schmidt values, and the second tensor is U†θ, which needs no
#inverse of a bond matrix (Hastings 2009)
function apply_pair!(AL::Vector, C::Vector, j::Integer, gate; trunc)
    @tensor θ[-1 -2 -3; -4] := AL[j][-1 -2; 1] * AL[j + 1][1 -3; -4]
    if isnothing(gate)
        θ = permute(θ, ((1, 3, 2), (4,)))
    else
        @tensor rotated[-1 -2 -3; -4] := gate[-2 -3; 1 2] * θ[-1 1 2; -4]
        θ = rotated
    end
    @tensor centred[-1 -2; -3 -4] := θ[-1 -2 -3; 1] * C[j + 1][1; -4]
    U, S, = svd_trunc!(centred; trunc)
    @tensor second[-1 -2; -3] := conj(U[1 2; -1]) * θ[1 2 -2; -3]
    AL[j], AL[j + 1], C[j] = U, second, S / norm(S)
    return nothing
end

#adjacent transpositions (a bubble sort: as many as there are inversions) that bring the sites,
#named by `labels`, to the order `target`
function reorder!(AL::Vector, C::Vector, labels::Vector, target::Vector; trunc)
    rank = Dict(label => i for (i, label) in enumerate(target))
    for _ in eachindex(labels), j in 1:(length(labels) - 1)
        rank[labels[j]] > rank[labels[j + 1]] || continue
        apply_pair!(AL, C, j, nothing; trunc)
        labels[j], labels[j + 1] = labels[j + 1], labels[j]
    end
    return nothing
end

#One slice per cell from a state with two: the gauge transformation X that best relates the two
#slices is the leading eigenvector of the mixed transfer matrix (eigenvalue 1 for a state
#invariant under translations by one slice). Returns the two candidates, X·(first slice) and
#(second slice)·X†
function one_slice_candidates(ψ::InfiniteMPS)
    W = length(ψ) ÷ 2
    A, B = ψ.AR[1:W], ψ.AR[(W + 1):(2W)]
    function transfer(X, top, bottom)
        for (t, b) in Iterators.reverse(zip(top, bottom))
            @tensor Y[-1; -2] := t[-1 1; 2] * X[2; 3] * conj(b[-2 1; 3])
            X = Y
        end
        return X
    end
    mixed(X) = transfer(transfer(X, A, B), B, A)
    x0 = randn(Float64, left_virtualspace(ψ, W + 1) ← left_virtualspace(ψ, 1))
    _, vecs, = eigsolve(mixed, x0, 1, :LM; tol = 1.0e-12)
    #the map is real: the real and imaginary parts of the eigenvector are eigenvectors
    X = norm(real(vecs[1])) >= norm(imag(vecs[1])) ? real(vecs[1]) : imag(vecs[1])
    @tensor head[-1 -2; -3] := X[-1; 1] * A[1][1 -2; -3]
    @tensor tail[-1 -2; -3] := B[W][-1 -2; 1] * X'[1; -3]
    fromfirst = W == 1 ? [head] : [head, A[2:W]...]
    fromsecond = W == 1 ? [tail] : [B[1:(W - 1)]..., tail]
    return InfiniteMPS(fromfirst), InfiniteMPS(fromsecond)
end

"""
    refine_x(ψ, gas; χ, trunc_err=1e-10, single_site=true, work=4χ)

Refine in x a state of the gas: `ψ`, an infinite MPS at resolution r with one slice per cell, is
mapped by the wavelet circuit of `wMPS.MPSrefine` onto the scaling functions at r+1 and truncated
to the bond dimension `χ`. Returns `(ψ′, cyl′)` with `cyl′` the cylinder at r+1.

The circuit (D6) acts on every transverse mode k separately: a wavelet mode in the vacuum next to
every site, then three layers of two-mode rotations, between the scaling and the wavelet mode of
a slice (layers 1 and 3) or between the wavelet mode of a slice and the scaling mode of the next
one (layer 2). At M ≥ 1 two sites of the same k are not neighbours in the chain: between the
layers the sites of the W = 2M+1 modes are sorted by transpositions of neighbours, 5W(W-1)/2 per
slice in total (docs/04). Rotations and transpositions conserve K_y, the tensors keep the
symmetry and the scalar type of `ψ`, and the bonds are truncated on their Schmidt values, to
`trunc_err` and to at most `work` states inside the circuit.

The circuit is an exact embedding: up to the truncations (`χ`, `trunc_err`, and the Fock space:
the last layer can put up to 4 bosons in a mode, docs/04), the state with two slices per cell
that it produces has the energy of `ψ` at the same bare coupling. That state is what
`single_site = false` returns. A state invariant under translations by Δx is however not
invariant by Δx/2: by default it is then projected on one slice per cell with the gauge
transformation that best relates its two slices (as `wMPS.single_site`), which changes it and
its energy, by a few per cent at coarse r. Recalibrate before optimising again.
"""
function refine_x(
        ψ::InfiniteMPS, gas::BoseGas;
        χ::Integer, trunc_err::Real = 1.0e-10, single_site::Bool = true, work::Integer = 4χ
    )
    cyl = gas.cyl
    W = cellsize(cyl)
    length(ψ) == W || throw(ArgumentError("the unit cell of the state must be one slice"))
    gas.wavelet === :D6 || throw(ArgumentError("the refinement circuit is that of D6"))
    symmetry = sectortype(ψ)
    finer = Cylinder(; cyl.Ly, cyl.M, r = cyl.r + 1, cyl.d0, cyl.dk)
    ks = modes(cyl)
    trunc = truncrank(work) & truncerror(; atol = trunc_err)

    AL, C = AbstractTensorMap[], AbstractTensorMap[]
    for (i, k) in enumerate(ks)
        push!(AL, ψ.AL[i], vacuum_site(symmetry, right_virtualspace(ψ, i), k, localdim(cyl, k)))
        push!(C, ψ.C[i], ψ.C[i])
    end
    scaling, wavelet = [(k, :scaling) for k in ks], [(k, :wavelet) for k in ks]
    paired(x, y) = collect(Iterators.flatten(zip(x, y)))
    labels = paired(scaling, wavelet)
    for (layer, g) in enumerate((wMPS.A1, wMPS.A2, wMPS.A3))
        left, right = isodd(layer) ? (scaling, wavelet) : (wavelet, scaling)
        if layer > 1
            #the pairs of this layer straddle the cells of the previous one: separate the two
            #kinds of modes, move the window by half a cell, pair them again
            reorder!(AL, C, labels, vcat(right, left); trunc)
            AL, C, labels = circshift(AL, W), circshift(C, W), circshift(labels, W)
            reorder!(AL, C, labels, paired(left, right); trunc)
        end
        for (i, k) in enumerate(ks)
            apply_pair!(AL, C, 2i - 1, rotation_gate(symmetry, k, localdim(cyl, k), g); trunc)
        end
    end
    #two slices at r+1: the scaling modes, then the wavelet modes
    reorder!(AL, C, labels, vcat(scaling, wavelet); trunc)
    ψ2 = wMPS.trunc_bonds(InfiniteMPS([AL...]), χ)
    single_site || return ψ2, finer

    H = bose_cylinder(symmetry, BoseGas(finer; gas.μ, gas.c, gas.wavelet))
    candidates = one_slice_candidates(ψ2)
    return candidates[argmin([real(expectation_value(φ, H)) for φ in candidates])], finer
end

"""
    seed_sectors(ψ, extra; noise=1e-3)

The infinite MPS `ψ` with the virtual space `extra` added to every bond, filled with random
entries of size `noise`: the same state up to O(noise), with new symmetry sectors to grow into.

Needed after [`grow_modes`](@ref). The new sites are exactly in the vacuum, so no bond carries a
transverse momentum, and neither VUMPS, L-BFGS nor the two-site expansions can change that on the
bonds between slices: moving a boson of mode k ≠ 0 from one slice to the next changes two sites
that are not neighbours in the chain. An expansion only opens the bond inside the new pair
(+k, -k), and the optimisation then converges to the ground state without the new modes, at the
new coupling. With `extra = U1Space(q => 2 for q in -M:M if q != 0)` every bond can carry the new
momenta and the optimisation finds the rest.
"""
function seed_sectors(ψ::InfiniteMPS, extra::ElementarySpace; noise::Real = 1.0e-3)
    W = length(ψ)
    Vs = [left_virtualspace(ψ, i) ⊕ extra for i in 1:W]
    tensors = map(1:W) do i
        Vl, Vr = Vs[i], Vs[mod1(i + 1, W)]
        left = isometry(Vl, left_virtualspace(ψ, i))
        right = isometry(Vr, right_virtualspace(ψ, i))
        old = ψ.AL[i]
        @tensor embedded[-1 -2; -3] := left[-1; 1] * old[1 -2; 2] * right'[2; -3]
        embedded + noise * randn(Float64, Vl ⊗ physicalspace(ψ, i) ← Vr)
    end
    return InfiniteMPS(tensors)
end
