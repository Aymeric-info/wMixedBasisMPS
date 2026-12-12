################################################################################################
#Exact diagonalisation of a term list on a finite cylinder, at fixed particle number
#
#An oracle for the MPO and the MPS: it acts on Fock states directly with the term list, and never
#sees the automaton.
################################################################################################

"""
    fock_basis(cyl, nslices; N, K=0)

Fock states of a finite cylinder of `nslices` slices with `N` bosons and total transverse momentum
`K` (in units of 2π/Ly): the vectors of occupations of the nslices·W sites, in chain order, each
below the local dimension of its site.
"""
function fock_basis(cyl::Cylinder, nslices::Integer; N::Integer, K::Integer = 0)
    W, ks = cellsize(cyl), modes(cyl)
    L = nslices * W
    kmax = cyl.M
    basis = Vector{Int}[]
    occ = zeros(Int, L)
    function fill!(i, n, k)
        if i > L
            n == 0 && k == 0 && push!(basis, copy(occ))
            return
        end
        abs(k) <= n * kmax || return
        ki = ks[mod1(i, W)]
        for m in 0:min(n, localdim(cyl, ki) - 1)
            occ[i] = m
            fill!(i + 1, n - m, k - m * ki)
        end
        occ[i] = 0
        return
    end
    fill!(1, N, K)
    return basis
end

#⟨m - q + p| (a⁺)ᵖ aᑫ |m⟩ for matrices truncated to d states: normal order is exact on the
#truncated space, so the element is the untruncated one when the final state exists
function ladder_element(m::Integer, p::Integer, q::Integer, d::Integer)
    (m < q || m - q + p > d - 1) && return 0.0
    amp = 1.0
    for i in 0:(q - 1)
        amp *= sqrt(m - i)
    end
    for i in 1:p
        amp *= sqrt(m - q + i)
    end
    return amp
end

"""
    ed_hamiltonian(terms, cyl, nslices; N, K=0)

Matrix of the Hamiltonian `terms` on a finite cylinder of `nslices` slices with open ends (the
terms that fit inside, as [`automaton_mpo`](@ref) with `nslices`), in the sector of `N` bosons and
transverse momentum `K`. Returns `(H, basis)` with `H` sparse and `basis` from [`fock_basis`](@ref).
"""
function ed_hamiltonian(terms::TermList, cyl::Cylinder, nslices::Integer; N::Integer, K::Integer = 0)
    W, ks = terms.W, terms.ks
    L = nslices * W
    basis = fock_basis(cyl, nslices; N, K)
    index = Dict(b => i for (i, b) in enumerate(basis))
    dims = [localdim(cyl, ks[mod1(i, W)]) for i in 1:L]

    #each term as its operators (site in the window, p, q), filed under the slot of its first
    #annihilator: a term can only act on a state if that site is occupied, which fixes its slice
    byslot = [Tuple{Vector{NTuple{3, Int}}, Float64, Int}[] for _ in 1:W]
    for (s, γ) in terms.coeffs
        ops = [(i, terms.labels[o]...) for (i, o) in enumerate(s) if o != 1]
        first = ops[findfirst(op -> op[3] > 0, ops)][1]
        push!(byslot[mod1(first, W)], (ops, γ, first))
    end
    I, J, V = Int[], Int[], Float64[]
    state = zeros(Int, L)
    for (col, b) in enumerate(basis), site in findall(>(0), b), (ops, γ, first) in byslot[mod1(site, W)]
        shift = site - first
        (shift >= 0 && shift + ops[end][1] <= L) || continue
        amp = γ
        for (i, p, q) in ops
            amp *= ladder_element(b[shift + i], p, q, dims[shift + i])
            iszero(amp) && break
        end
        iszero(amp) && continue
        copyto!(state, b)
        for (i, p, q) in ops
            state[shift + i] += p - q
        end
        push!(I, index[state])
        push!(J, col)
        push!(V, amp)
    end
    return sparse(I, J, V, length(basis), length(basis)), basis
end

"""
    ed_groundstate(terms, cyl, nslices; N, K=0, nev=1)

Lowest `nev` energies and eigenvectors of [`ed_hamiltonian`](@ref): `(E, vectors, basis)`. Dense
diagonalisation up to 3000 states, Lanczos beyond.
"""
function ed_groundstate(terms::TermList, cyl::Cylinder, nslices::Integer; N::Integer, K::Integer = 0, nev::Integer = 1)
    H, basis = ed_hamiltonian(terms, cyl, nslices; N, K)
    n = size(H, 1)
    n > 0 || throw(ArgumentError("the sector N = $N, K = $K is empty"))
    if n <= 3000
        F = eigen(Symmetric(Matrix(H)))
        return F.values[1:min(nev, n)], [F.vectors[:, i] for i in 1:min(nev, n)], basis
    end
    vals, vecs, info = eigsolve(x -> H * x, normalize(ones(n) .+ 0.01 .* randn(n)), nev, :SR;
                                ishermitian = true, tol = 1.0e-12, krylovdim = max(30, 2nev + 10), maxiter = 500)
    info.converged >= nev || @warn "Lanczos did not converge" info.normres
    return vals[1:nev], vecs[1:nev], basis
end
