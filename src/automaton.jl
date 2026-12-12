################################################################################################
#Slice-graded exact automaton: the Jordan form MPO of a term list with a cell of W sites
#
#Generalisation of `wMPS.exact_mpo_data` to a unit cell of several sites. A partially emitted
#term is the prefix u of a window string; the rest of the chain only sees the functional
#row(u): v ↦ coeffs[u·v] on the suffixes v that can complete it. The internal states after the
#ℓ-th site of the window are an orthonormal basis of the span of these rows, one SVD per class
#(ℓ, ΔN, ΔK_y), and the MPO blocks are the maps "append one operator" between consecutive bases:
#nothing is solved for, and nothing is truncated but exact linear dependencies.
#
#Because the terms are anchored on their leftmost slice, ℓ = gW + b: b = 1..W is the bond of the
#cell and g = 0..R, the slice grade, counts the slices since the anchor. Grading by ℓ rather than
#by g would not change the states, but a state must not remember on which site of its anchor
#slice the term started: all the sites of a slice share the grade, and this is what keeps the sum
#over the transverse momenta inside one state (pair and density channels), hence a bond
#dimension linear in M (docs/05).
#
#For MPSKit each grade is one virtual level, whose space holds all the states of that grade:
#7 levels (start, g = 0..4, end) for D6 at any M. Inside a slice a site maps a grade to itself, a
#diagonal entry of the Jordan matrix that is not the identity, and the first site of the slice
#maps g to g+1, so that no level has a diagonal entry at every site: the MPO is upper triangular
#site by site and nilpotent over the cell, as the environments require.
################################################################################################

"""
    SliceAutomaton

Blocks of the Jordan form MPO of a [`TermList`](@ref), with a cell of W sites (see
[`slice_automaton`](@ref)). For the site j of the cell and an input grade g (index g+1):

  * `D[j][o]`: coefficient of the on-site operator o (start → end);
  * `C[j][o, β]`: a term starts at site j (start → state β of grade 0 on the bond after j);
  * `A[j][g+1][o, α, β]`: state α of grade g on the bond before j → state β on the bond after j,
    of the same grade for j > 1 and of grade g+1 for j = 1;
  * `B[j][g+1][o, α]`: the term ends at site j (state α → end).

`charges[b][g+1][α] = (ΔN, ΔK_y)` are the charges of the state α of grade g on the bond after the
site b (b = W is the bond between two slices). `kept` and `dropped` are the smallest singular
value kept and the largest one discarded, relative to the largest of their class. `span` is the
largest part of a coefficient prefix·suffix that the states of the class of the prefix do not
represent, relative to the largest coefficient of the same degree (one-body or quartic; the
quartic one for strings that are not terms): it bounds what is lost and any spurious term.
"""
struct SliceAutomaton
    W::Int
    R::Int
    D::Vector{Vector{Float64}}
    C::Vector{Matrix{Float64}}
    A::Vector{Vector{Array{Float64, 3}}}
    B::Vector{Vector{Matrix{Float64}}}
    charges::Vector{Vector{Vector{NTuple{2, Int}}}}
    kept::Float64
    dropped::Float64
    span::Float64
end

"""
    bond_dimensions(automaton)

MPO bond dimension on each of the W bonds of the cell, the last one being the bond between two
slices, counting the "not started" and "done" levels.
"""
bond_dimensions(aut::SliceAutomaton) = [2 + sum(length, aut.charges[b]) for b in 1:aut.W]

#the rows of one class (ℓ, charge): prefixes × suffixes
mutable struct PrefixClass
    rows::Dict{Vector{Int}, Int}
    cols::Dict{Vector{Int}, Int}
    I::Vector{Int}
    J::Vector{Int}
    V::Vector{Float64}
    E::Matrix{Float64}        #orthonormal basis of the row space, columns scaled to unit norm
    scale::Vector{Float64}    #norms of the columns
    P::Matrix{Float64}        #coordinates of the rows
    PrefixClass() = new(Dict{Vector{Int}, Int}(), Dict{Vector{Int}, Int}(), Int[], Int[], Float64[])
end

function dense_matrix(cl::PrefixClass)
    H = zeros(length(cl.rows), length(cl.cols))
    for (i, j, v) in zip(cl.I, cl.J, cl.V)
        H[i, j] += v
    end
    return H
end

#every cut of every term: classes[ℓ][charge of the prefix], and the on-site terms
function prefix_classes(terms::TermList)
    W, len = terms.W, (terms.R + 1) * terms.W
    classes = [Dict{NTuple{2, Int}, PrefixClass}() for _ in 1:(len - 1)]
    D = [zeros(length(terms.labels)) for _ in 1:W]
    for (s, γ) in terms.coeffs
        length(s) == len || throw(ArgumentError("window strings must have length $len"))
        first, last = findfirst(!=(1), s), findlast(!=(1), s)
        !isnothing(first) && first <= W || throw(ArgumentError("terms must be anchored on their leftmost slice"))
        if first == last
            D[first][s[first]] += γ
            continue
        end
        charge = (0, 0)
        for ℓ in first:(last - 1)
            charge = charge .+ operator_charge(terms, s[ℓ], ℓ)
            cl = get!(PrefixClass, classes[ℓ], charge)
            push!(cl.I, get!(cl.rows, s[1:ℓ], length(cl.rows) + 1))
            push!(cl.J, get!(cl.cols, s[(ℓ + 1):last], length(cl.cols) + 1))
            push!(cl.V, γ)
        end
        charge .+ operator_charge(terms, s[last], last) == (0, 0) ||
            throw(ArgumentError("terms must conserve the particle number and the transverse momentum"))
    end
    return classes, D
end

#Orthonormal basis of the row space of H, with the smallest relative singular value kept and the
#largest one discarded. The rank is read on the matrix with its rows scaled to unit norm: this
#does not change their span, only what the SVD calls small, and the one prefix of a class that
#also starts a hopping (2³ʳK) no longer hides the others. But in that scaling every row is only
#as accurate as the noise of the smallest ones (1e-13, the accuracy of Γ4). So the dominant
#directions are taken from the SVD of H itself, and completed with what the scaled basis adds.
function rowspace_basis(H::AbstractMatrix, rtol::Real)
    F = svd(H ./ [norm(row) for row in eachrow(H)])
    n = count(>(rtol * F.S[1]), F.S)
    kept = F.S[n] / F.S[1]
    dropped = n < length(F.S) ? F.S[n + 1] / F.S[1] : 0.0
    F0 = svd(H)
    ndom = min(n, count(>(1.0e-6 * F0.S[1]), F0.S))
    dominant = F0.Vt[1:ndom, :]
    ndom == n && return dominant, kept, dropped
    extra = F.Vt[1:n, :]
    extra -= (extra * dominant') * dominant
    G = svd(extra)
    G.S[n - ndom] > 0.5 && (n == length(G.S) || G.S[n - ndom + 1] < 1.0e-6) ||
        @warn "the dominant rows are not in the span of the scaled basis" G.S
    return [dominant; G.Vt[1:(n - ndom), :]], kept, dropped
end

"""
    slice_automaton(terms; rtol=1e-8)

Exact Jordan form MPO of the [`TermList`](@ref) `terms`, graded by slices, as a
[`SliceAutomaton`](@ref). `rtol` is the relative singular value under which a direction of a
class of prefixes counts as an exact linear dependency. The columns (suffixes) and then the rows
(prefixes) are scaled to unit norm before the SVD, so that the threshold does not see the spread
of the prefactors, from 2³ʳK to 2²ʳcΓ4/Ly; what remains is the structure of Γ4, whose smallest
genuine direction is 3e-4 for D6 and 4e-6 for D8, against 1e-13 and 5e-12 (the accuracy of the
tabulated Γ4) for the discarded ones: the default `rtol` sits in the middle of the gap for both.
A warning is raised if the gap closes. Certify the result with [`automaton_residual`](@ref).
"""
function slice_automaton(terms::TermList; rtol::Real = 1.0e-8)
    W, R, nops = terms.W, terms.R, length(terms.labels)
    len = (R + 1) * W
    classes, D = prefix_classes(terms)

    scales = degree_scales(terms)
    smallest = minimum(values(scales))
    kept, dropped, span = 1.0, 0.0, 0.0
    for ℓ in 1:(len - 1), cl in values(classes[ℓ])
        H = dense_matrix(cl)
        cl.scale = [norm(col) for col in eachcol(H)]
        H ./= cl.scale'
        cl.E, k, d = rowspace_basis(H, rtol)
        cl.P = H * cl.E'
        kept, dropped = min(kept, k), max(dropped, d)
        #what the states miss of each string prefix·suffix, relative to the scale of its degree
        creators(u) = sum(terms.labels[o][1] for o in u)
        rowdegree, coldegree = zeros(Int, length(cl.rows)), zeros(Int, length(cl.cols))
        foreach(((u, i),) -> rowdegree[i] = creators(u), cl.rows)
        foreach(((v, j),) -> coldegree[j] = creators(v), cl.cols)
        weights = [get(scales, rowdegree[i] + coldegree[j], smallest) for i in eachindex(rowdegree), j in eachindex(coldegree)]
        span = max(span, maximum(abs.(H - cl.P * cl.E) .* cl.scale' ./ weights))
    end
    (dropped > 1.0e-2 * rtol || kept < 10 * rtol) &&
        @warn "the gap between kept and discarded directions is narrow: check the residual" kept dropped rtol

    #states after the ℓ-th site: the classes in the order of their charges
    order = [sort!(collect(keys(classes[ℓ]))) for ℓ in 1:(len - 1)]
    offset = [cumsum([0; [size(classes[ℓ][q].E, 1) for q in order[ℓ]]]) for ℓ in 1:(len - 1)]
    nstates(ℓ) = ℓ < len ? offset[ℓ][end] : 0
    range(ℓ, q) = (i = findfirst(==(q), order[ℓ]); (offset[ℓ][i] + 1):offset[ℓ][i + 1])

    #append the operator o at the site ℓ+1: A (to the states after ℓ+1) and B (the term ends)
    function step(ℓ)
        A = zeros(nops, nstates(ℓ), nstates(ℓ + 1))
        B = zeros(nops, nstates(ℓ))
        for q in order[ℓ], o in 1:nops
            cl = classes[ℓ][q]
            if o != 1
                i = get(cl.cols, [o], 0)
                i == 0 || (B[o, range(ℓ, q)] .= cl.E[:, i] .* cl.scale[i])
            end
            ℓ + 1 < len || continue
            q′ = q .+ operator_charge(terms, o, ℓ + 1)
            haskey(classes[ℓ + 1], q′) || continue
            cl′ = classes[ℓ + 1][q′]
            shifted = zeros(size(cl.E, 1), length(cl′.cols))
            for (v, j) in cl′.cols
                i = get(cl.cols, vcat(o, v), 0)
                i == 0 || (shifted[:, j] .= cl.E[:, i] .* (cl.scale[i] / cl′.scale[j]))
            end
            A[o, range(ℓ, q), range(ℓ + 1, q′)] = shifted * cl′.E'
        end
        return A, B
    end

    C = map(1:W) do j
        Cj = zeros(nops, nstates(j))
        for o in 2:nops
            q = operator_charge(terms, o, j)
            haskey(classes[j], q) || continue
            i = get(classes[j][q].rows, [ones(Int, j - 1); o], 0)
            i == 0 || (Cj[o, range(j, q)] .= classes[j][q].P[i, :])
        end
        return Cj
    end

    #the site j takes the states after ℓ = gW + j - 1, on the bond W of the previous slice for j = 1
    As = [Array{Float64, 3}[] for _ in 1:W]
    Bs = [Matrix{Float64}[] for _ in 1:W]
    for j in 1:W, g in 0:R
        ℓ = j == 1 ? (g + 1) * W : g * W + j - 1
        ℓ < len || continue
        A, B = step(ℓ)
        push!(As[j], A)
        push!(Bs[j], B)
    end
    charges = [[ℓ < len ? reduce(vcat, [fill(q, length(range(ℓ, q))) for q in order[ℓ]]; init = NTuple{2, Int}[]) :
                NTuple{2, Int}[] for ℓ in (b .+ W .* (0:R))] for b in 1:W]
    return SliceAutomaton(W, R, D, C, As, Bs, charges, kept, dropped, span)
end

#largest coefficient among the terms with the same number of creation operators: the one-body
#terms (2³ʳK) must not set the scale for the quartic ones (2²ʳcΓ4/Ly)
function degree_scales(terms::TermList)
    scales = Dict{Int, Float64}()
    for (s, γ) in terms.coeffs
        n = sum(terms.labels[o][1] for o in s)
        scales[n] = max(get(scales, n, 0.0), abs(γ))
    end
    return scales
end
term_scale(terms::TermList, scales, s) = scales[sum(terms.labels[o][1] for o in s)]

"""
    automaton_residual(automaton, terms)

Certificate of the automaton: the largest error on a coefficient of `terms` when every monomial
is read back as the product C A ⋯ A B of the blocks (D for an on-site one), relative to the
largest coefficient of the same degree (one-body or quartic). Reported energies must come from an
MPO whose residual is below 1e-12 (docs/00). Together with `automaton.span`, which says that
every prefix is represented by its states, it also excludes spurious terms: the state reached by
a string that is not a prefix of a term is zero by construction (the argument of
`wMPS.mpo_data_residual`).
"""
function automaton_residual(aut::SliceAutomaton, terms::TermList)
    W = aut.W
    scales = degree_scales(terms)
    res = 0.0
    for (s, γ) in terms.coeffs
        first, last = findfirst(!=(1), s), findlast(!=(1), s)
        scale = term_scale(terms, scales, s)
        if first == last
            res = max(res, abs(aut.D[first][s[first]] - γ) / scale)
            continue
        end
        x = aut.C[first][s[first], :]
        for ℓ in (first + 1):last
            j, g = mod1(ℓ, W), (ℓ - 1) ÷ W
            gin = j == 1 ? g : g + 1       #index of the input grade in A[j] and B[j]
            if ℓ == last
                res = max(res, abs(dot(x, @view aut.B[j][gin][s[ℓ], :]) - γ) / scale)
            else
                x = (@view aut.A[j][gin][s[ℓ], :, :])' * x
            end
        end
    end
    return res
end

"""
    spurious_residual(automaton, terms)

Largest error of the automaton on the strings obtained from a term by changing its last operator
or by ending it one site early, most of which are not in `terms` and must get a zero coefficient.
The error is relative to the largest coefficient of the same degree (the quartic one for strings
of another degree): a direct probe of what [`automaton_residual`](@ref) and `automaton.span`
exclude by construction.
"""
function spurious_residual(aut::SliceAutomaton, terms::TermList)
    W, nops = aut.W, length(terms.labels)
    scales = degree_scales(terms)
    smallest = minimum(values(scales))
    res = 0.0
    for (s, γ) in terms.coeffs
        first, last = findfirst(!=(1), s), findlast(!=(1), s)
        first == last && continue
        x = aut.C[first][s[first], :]
        for ℓ in (first + 1):last
            j, g = mod1(ℓ, W), (ℓ - 1) ÷ W
            gin = j == 1 ? g : g + 1
            for o in 2:nops
                (ℓ == last && o == s[ℓ]) && continue
                t = [s[1:(ℓ - 1)]; o; ones(Int, length(s) - ℓ)]
                scale = get(scales, sum(terms.labels[p][1] for p in t), smallest)
                res = max(res, abs(dot(x, @view aut.B[j][gin][o, :]) - get(terms.coeffs, t, 0.0)) / scale)
            end
            ℓ == last || (x = (@view aut.A[j][gin][s[ℓ], :, :])' * x)
        end
    end
    return res
end

"""
    minimal_ranks(terms; rtol=1e-12)

Smallest MPO bond dimension on each bond of the cell: 2 plus the rank of the matrix
prefixes × suffixes of all the terms that cross the bond, all grades together. Reaching it means
mixing the grades, which costs the nilpotency of the automaton: it is a reference for the
slice-graded construction ([`bond_dimensions`](@ref)), not a target (docs/05).
"""
function minimal_ranks(terms::TermList; rtol::Real = 1.0e-12)
    W, len = terms.W, (terms.R + 1) * terms.W
    return map(1:W) do b
        classes = Dict{NTuple{2, Int}, PrefixClass}()
        for (s, γ) in terms.coeffs
            first, last = findfirst(!=(1), s), findlast(!=(1), s)
            for ℓ in b:W:(len - 1)
                first <= ℓ < last || continue
                charge = reduce(.+, [operator_charge(terms, s[i], i) for i in first:ℓ])
                cl = get!(PrefixClass, classes, charge)
                push!(cl.I, get!(cl.rows, s[1:ℓ], length(cl.rows) + 1))
                push!(cl.J, get!(cl.cols, s[(ℓ + 1):last], length(cl.cols) + 1))
                push!(cl.V, γ)
            end
        end
        2 + sum(values(classes)) do cl
            H = dense_matrix(cl)
            H ./= [norm(col) for col in eachcol(H)]'
            S = svdvals(H ./ [norm(row) for row in eachrow(H)])
            count(>(rtol * S[1]), S)
        end
    end
end
