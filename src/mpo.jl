    ################################################################################################
#Jordan form MPO with a cell of several sites and K_y charges
################################################################################################

isidentity(w) = w isa Number && isone(w)

#space of one MPO virtual level of K_y charge q
level_space(::Type{<:ComplexSpace}, q::Integer) = ℂ^1
level_space(::Type{<:GradedSpace{U1Irrep}}, q::Integer) = U1Space(q => 1)

"""
    mpo_entry(mat, P, qin, qout)

The on-site operator `mat`, a matrix in the Fock basis of the physical space `P`, as an entry of
an MPO matrix between virtual levels of K_y charges `qin` (left) and `qout` (right). The operator
must change the charge of the site by `qout - qin`: for a site of transverse mode k, `a⁺` needs
`qout = qin + k` and `a` needs `qout = qin - k`, otherwise TensorKit throws. The charges are
ignored when `P` has no symmetry.
"""
function mpo_entry(mat::AbstractMatrix, P::ElementarySpace, qin::Integer, qout::Integer)
    d = dim(P)
    size(mat) == (d, d) || throw(ArgumentError("operator of size $(size(mat)) on a space of dimension $d"))
    S = typeof(P)
    return TensorMap(reshape(convert(Matrix{Float64}, mat), 1, d, d, 1),
                     level_space(S, qin) ⊗ P ← P ⊗ level_space(S, qout))
end

"""
    jordan_mpo(Ps, Ws, qs)

`InfiniteMPOHamiltonian` (Float64) whose unit cell has one site per entry of `Ps`, from one Jordan
form matrix per site,

    W = [ 1  C  D ;  0  A  B ;  0  0  1 ].

`Ws[i][α, β]` is the on-site operator emitted at site `i` between the virtual levels `α` (left)
and `β` (right): `missing`, the number `1.0` for the identity, or a matrix in the Fock basis of
`Ps[i]`. `qs[i][α]` is the K_y charge of level `α` on the bond to the left of site `i`. The first
and last levels are the "not started" and "done" states, of charge 0.

Requirements of MPSKit's environments, all checked here: the same number of levels on every
bond, every `W` upper triangular in this common labelling of the levels, and the identity at the
two corners of every `W`. A level in between may carry the identity on its diagonal at some sites
of the cell only (a term passing over sites it does not act on): with the identity at every site
MPSKit would take it for a second "done" level and return a wrong energy without any error.
`expectation_value(ψ, H)` is the energy of the whole cell, not per site.

MPSKit's own `InfiniteMPOHamiltonian(Ws)` deduces the spaces of the levels from the entries, and
fails for a cell of several sites when an identity links two levels that are both still unknown
(MPSKit 0.13, `dense-blas`). Here the charges are an input, so nothing has to be deduced.
"""
function jordan_mpo(Ps::AbstractVector{S}, Ws::AbstractVector{<:AbstractMatrix},
                    qs::AbstractVector{<:AbstractVector{<:Integer}}) where {S <: ElementarySpace}
    L = length(Ps)
    length(Ws) == length(qs) == L || throw(ArgumentError("one matrix and one list of charges per site"))
    nl = length(first(qs))
    for i in 1:L
        size(Ws[i]) == (nl, nl) && length(qs[i]) == nl ||
            throw(ArgumentError("site $i: the same $nl levels are needed on every bond"))
        qs[i][1] == qs[i][end] == 0 || throw(ArgumentError("the first and last levels must be neutral"))
        all(ismissing, Ws[i][α, β] for α in 1:nl, β in 1:nl if β < α) ||
            throw(ArgumentError("site $i: the MPO must be upper triangular"))
        isidentity(Ws[i][1, 1]) && isidentity(Ws[i][nl, nl]) ||
            throw(ArgumentError("site $i: the first and last diagonal entries must be 1.0"))
    end
    for α in 2:(nl - 1)
        all(i -> isidentity(Ws[i][α, α]), 1:L) &&
            throw(ArgumentError("level $α has the identity on its diagonal at every site"))
    end

    Vs = [SumSpace(S[level_space(S, q) for q in qs[i]]) for i in 1:L]
    tensors = map(1:L) do i
        j = mod1(i + 1, L)
        W = jordanmpotensortype(S, Float64)(undef, Vs[i] ⊗ Ps[i] ← Ps[i] ⊗ Vs[j])
        for (I, w) in enumerate(Ws[i])
            ismissing(w) && continue
            α, β = Tuple(CartesianIndices(Ws[i])[I])
            if w isa Number
                isone(w) || throw(ArgumentError("site $i: a number entry must be 1 (the identity)"))
                W[I] = BraidingTensor{Float64}(eachspace(W)[I])
            else
                W[I] = mpo_entry(w, Ps[i], qs[i][α], qs[j][β])
            end
        end
        return W
    end
    return InfiniteMPOHamiltonian(tensors)
end
