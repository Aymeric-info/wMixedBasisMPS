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
function grow_modes(ψ::InfiniteMPS, cyl::Cylinder)
    W = cellsize(cyl)
    length(ψ) == W || throw(ArgumentError("the unit cell of the state must be one slice"))
    symmetry = sectortype(ψ)
    bigger = Cylinder(; cyl.Ly, M = cyl.M + 1, cyl.r, cyl.d0, cyl.dk)
    V = right_virtualspace(ψ, W)
    vacuum = map((cyl.M + 1, -(cyl.M + 1))) do k
        P = mode_space(symmetry, k, cyl.dk)
        arr = zeros(dim(V), cyl.dk, dim(V))
        arr[:, fock_positions(symmetry, k, cyl.dk)[1], :] = Matrix{Float64}(I, dim(V), dim(V))
        TensorMap(arr, V ⊗ P ← V)
    end
    return InfiniteMPS([ψ.AL[1:W]..., vacuum...]), bigger
end

#the same tensor with real entries; the gates of the refinement circuit are real matrices stored
#as ComplexF64 in wMPS
real_tensor(t::AbstractTensorMap) = TensorMap(real(convert(Array, t)), space(t))

"""
    refine_x(ψ, gas; χ, trunc_err=1e-10, single_site=true)

Refine in x a state of the gas at M = 0: `ψ`, an infinite MPS at resolution r with one site per
cell, is mapped by the wavelet circuit of `wMPS.MPSrefine` (D6: a wavelet mode in the vacuum next
to every site, then three layers of two-mode rotations) onto the scaling functions at r+1 and
truncated to the bond dimension `χ`. Returns `(ψ′, cyl′)` with `cyl′` the cylinder at r+1.

The circuit is an exact embedding: up to the truncations (`χ`, `trunc_err`, and the Fock space:
the second layer can put up to 4 bosons in a mode, docs/04), the state with two sites per cell
that it produces has the energy of `ψ` at the same bare coupling. That state is what
`single_site = false` returns. A state invariant under translations by Δx is however not
invariant by Δx/2: by default it is then projected on one site per cell with the gauge
transformation that best relates its two sites (`wMPS.single_site`), which changes it and its
energy, by a few per cent at coarse r. Recalibrate before optimising again.

All tensors stay real; the K_y symmetry is kept (at M = 0 every state is neutral). At M ≥ 1 the
gates would link sites 2M+1 apart: refine at M = 0, then [`grow_modes`](@ref).
"""
function refine_x(ψ::InfiniteMPS, gas::BoseGas; χ::Integer, trunc_err::Real = 1.0e-10, single_site::Bool = true)
    cyl = gas.cyl
    cyl.M == 0 && length(ψ) == 1 || throw(ArgumentError("refine_x needs M = 0 and one site per cell"))
    gas.wavelet === :D6 || throw(ArgumentError("the refinement circuit is that of D6"))
    d = cyl.d0
    finer = Cylinder(; cyl.Ly, M = 0, r = cyl.r + 1, cyl.d0, cyl.dk)
    H = bose_cylinder(Trivial, BoseGas(finer; gas.μ, gas.c, gas.wavelet))

    arr = convert(Array, ψ.AL[1])
    A = TensorMap(arr, ℂ^size(arr, 1) ⊗ ℂ^d ← ℂ^size(arr, 3))
    G1, G2, G3 = (real_tensor(wMPS.Afock(g, d)) for g in (wMPS.A1, wMPS.A2, wMPS.A3))
    V = real_tensor(wMPS.Vfock(d, d - 1))
    split(t) = svd_trunc!(permute(t, ((1, 2), (3, 4))); trunc = truncerror(; atol = trunc_err))
    back(t) = permute(t, ((1, 2), (3,)))

    @tensor step1[-1 -2 -3; -4] := A[-1 1; -4] * V[2 3; 1] * G1[-2 -3; 2 3]
    U1, s1, V1 = split(step1)
    s1 /= norm(s1)
    @tensor step2[-1 -2 -3; -4] := s1[-1; 1] * back(V1)[1 2; 3] * U1[3 4; 5] * s1[5; -4] * G2[-2 -3; 2 4]
    U2, s2, V2 = split(step2)
    s2 /= norm(s2)
    @tensor step3[-1 -2 -3; -4] := s2[-1; 1] * back(V2)[1 2; 3] * inv(s1)[3; 4] * U2[4 5; 6] * s2[6; -4] * G3[-2 -3; 2 5]
    U3, s3, V3 = split(step3)
    s3 /= norm(s3)
    @tensor last[-1 -2; -3] := s3[-1; 1] * back(V3)[1 -2; 2] * inv(s2)[2; -3]
    ψ2 = wMPS.trunc_bonds(InfiniteMPS([U3, last]), χ)

    #back to the symmetry of ψ: every state is neutral at M = 0
    symmetry = sectortype(ψ)
    function graded(φ::InfiniteMPS)
        symmetry === Trivial && return φ
        tensors = map(1:length(φ)) do i
            arr = convert(Array, φ.AL[i])
            Vl = charged_space(symmetry, fill((0, 0), size(arr, 1)))[1]
            Vr = charged_space(symmetry, fill((0, 0), size(arr, 3)))[1]
            TensorMap(arr, Vl ⊗ mode_space(symmetry, 0, d) ← Vr)
        end
        return InfiniteMPS(tensors)
    end
    single_site || return graded(ψ2), finer

    #one site per cell: the gauge transformation between the two sites is the leading eigenvector
    #of the mixed transfer matrix (eigenvalue 1 for a state invariant under one-site translations)
    B1, B2 = ψ2.AR[1], ψ2.AR[2]
    dim(left_virtualspace(ψ2, 1)) == dim(left_virtualspace(ψ2, 2)) ||
        throw(ArgumentError("the two bonds of the refined state have different dimensions: lower χ"))
    mixed(X) = @tensor Y[-1; -2] := B2[-1 1; 2] * B1[2 3; 5] * conj(B1[-2 1; 4]) * conj(B2[4 3; 6]) * X[5; 6]
    x0 = TensorMap(Matrix{Float64}(I, dim(space(B1, 3)), dim(space(B2, 3))), space(B1, 3)' ← space(B2, 3)')
    _, vecs, = eigsolve(mixed, x0, 1, :LM; tol = 1.0e-12)
    X = vecs[1]
    X = real(X / (X[argmax(abs.(X.data))] / abs(X[argmax(abs.(X.data))])))
    @tensor fromB[-1 -2; -3] := B2[-1 -2; 1] * X'[1; -3]
    @tensor fromA[-1 -2; -3] := X[-1; 1] * B1[1 -2; -3]
    candidates = [InfiniteMPS([t]) for t in (fromA, fromB)]
    best = candidates[argmin([real(expectation_value(φ, H)) for φ in candidates])]
    return graded(best), finer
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
