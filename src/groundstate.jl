################################################################################################
#Initial states and ground state search
################################################################################################

"""
    ky_space(n0, n1, n2, …)

Virtual space with `n0` states of K_y charge 0, `n1` of each of the charges ±1, `n2` of each of
±2, and so on. VUMPS and gradient descent never create a sector: a charge that is absent here
stays absent, and with `ky_space(n0)` alone every site with k ≠ 0 is frozen in the vacuum.
"""
ky_space(ns::Integer...) = U1Space(q => ns[abs(q) + 1] for q in (1 - length(ns)):(length(ns) - 1))

"""
    random_mps(cyl, symmetry, V)

Random real `InfiniteMPS` with one slice of `cyl` as unit cell and the virtual space `V` on every
bond: a `ky_space` with `symmetry = U1Irrep`, a `ℂ^χ` with `Trivial`.
"""
random_mps(cyl::Cylinder, symmetry::Type{<:Sector}, V::ElementarySpace) =
    InfiniteMPS(randn, Float64, physical_spaces(cyl, symmetry), fill(V, cellsize(cyl)))

"""
    groundstate(ψ, H; expansions=0, expand_by=6, tol=1e-8, vumps_tol=1e-4, vumps_maxiter=100,
                maxiter=500, memory=30, verbosity=1)

Ground state of `H` starting from `ψ`: VUMPS down to the Galerkin error `vumps_tol`, then
`expansions` rounds of "add `expand_by` states to every bond, VUMPS again", and finally L-BFGS on
the Grassmann manifold down to the gradient norm `tol`. Returns `(ψ, envs)`. The energy of the
cell is `expectation_value(ψ, H, envs)`. With the default `verbosity = 1` only the warnings show:
a VUMPS stage that stops at `vumps_maxiter` is harmless, an L-BFGS that does not converge is not.

As in wMPS, VUMPS is only a coarse first stage and L-BFGS does the convergence: near its fixed
point VUMPS can stall for hundreds of iterations, and below ~1e-9 its environments are asked for
a residual (1e-14) under their round-off floor, so that every linear solve runs to its last
iteration.

The expansion (`OptimalExpand`) takes the new states from a two-site update, so it puts them in
the K_y sectors that lower the energy, bond by bond, and opens sectors that are absent. This
matters inside a slice: on the bond between the sites +k and -k the charges are not distributed
as on the bond between two slices, and the same hand-made space on every bond wastes most of its
states. Start small and let the expansions choose.
"""
function groundstate(ψ::InfiniteMPS, H::InfiniteMPOHamiltonian; expansions::Integer = 0,
                     expand_by::Integer = 6, tol::Real = 1.0e-8, vumps_tol::Real = 1.0e-4,
                     vumps_maxiter::Integer = 100, maxiter::Integer = 500, memory::Integer = 30,
                     verbosity::Integer = 1)
    vumps = VUMPS(; tol = vumps_tol, maxiter = vumps_maxiter, verbosity)
    ψ, envs, = find_groundstate(ψ, H, vumps)
    for _ in 1:expansions
        ψ, envs = changebonds(ψ, H, OptimalExpand(; trscheme = truncrank(expand_by)), envs)
        ψ, envs, = find_groundstate(ψ, H, vumps, envs)
    end
    lbfgs = GradientGrassmann(; method = LBFGS(memory; gradtol = tol, maxiter, verbosity))
    ψ, envs, = find_groundstate(ψ, H, lbfgs, envs)
    return ψ, envs
end

"""
    occupations(ψ)

Occupation ⟨a⁺a⟩ of every site of the unit cell of `ψ`.
"""
function occupations(ψ::InfiniteMPS)
    return map(1:length(ψ)) do i
        P = physicalspace(ψ, i)
        number = TensorMap(diagm(0.0:(dim(P) - 1)), P ← P)
        return real(expectation_value(ψ, i => number))
    end
end
