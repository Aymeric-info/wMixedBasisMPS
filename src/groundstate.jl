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
                maxiter=500, memory=30, finish=true, verbosity=1)

Ground state of `H` starting from `ψ`: VUMPS down to the Galerkin error `vumps_tol`, then
`expansions` rounds of "add `expand_by` states to every bond, VUMPS again", and finally L-BFGS on
the Grassmann manifold down to the gradient norm `tol`. Returns `(ψ, envs)`. The energy of the
cell is `expectation_value(ψ, H, envs)`. With the default `verbosity = 1` only the warnings show:
a VUMPS stage that stops at `vumps_maxiter` is harmless, an L-BFGS that does not converge is not.

`finish = false` skips the L-BFGS stage: use it for the intermediate steps of a growth in bond
dimension, where converging a state that is about to be expanded is wasted time (L-BFGS is half
of the cost of a step on the gapless cylinder). The energy error is the square of the gradient
norm, so `tol = 1e-5` is already far below the entanglement error of the states reachable here.

As in wMPS, VUMPS is only a coarse first stage and L-BFGS does the convergence: near its fixed
point VUMPS can stall for hundreds of iterations, and below ~1e-9 its environments are asked for
a residual (1e-14) under their round-off floor, so that every linear solve runs to its last
iteration. `vumps_maxiter = 0` skips VUMPS: from a state that is already close, such as one
refined in x, L-BFGS alone is faster (at Δx = ξ/8 a VUMPS iteration costs 4 s against 0.25 s
and stalls at a Galerkin error of 2e-4).

The expansion (`OptimalExpand`) takes the new states from a two-site update, so it puts them in
the K_y sectors that lower the energy, bond by bond, and opens sectors that are absent. This
matters inside a slice: on the bond between the sites +k and -k the charges are not distributed
as on the bond between two slices, and the same hand-made space on every bond wastes most of its
states. Start small and let the expansions choose.
"""
function groundstate(ψ::InfiniteMPS, H::InfiniteMPOHamiltonian; expansions::Integer = 0,
                     expand_by::Integer = 6, tol::Real = 1.0e-8, vumps_tol::Real = 1.0e-4,
                     vumps_maxiter::Integer = 100, maxiter::Integer = 500, memory::Integer = 30,
                     finish::Bool = true, verbosity::Integer = 1)
    vumps = VUMPS(; tol = vumps_tol, maxiter = vumps_maxiter, verbosity)
    ψ, envs = vumps_maxiter == 0 ? (ψ, environments(ψ, H)) : find_groundstate(ψ, H, vumps)[1:2]
    for _ in 1:expansions
        ψ, envs = changebonds(ψ, H, OptimalExpand(; trscheme = truncrank(expand_by)), envs)
        ψ, envs, = find_groundstate(ψ, H, vumps, envs)
    end
    finish || return ψ, envs
    lbfgs = GradientGrassmann(; method = LBFGS(memory; gradtol = tol, maxiter, verbosity))
    ψ, envs, = find_groundstate(ψ, H, lbfgs, envs)
    return ψ, envs
end

"""
    finite_groundstate(gas, nslices; N, K=0, χ=100, tol=1e-10, sweeps=10, maxiter=50, init=20, verbosity=0)

Ground state of the gas on a finite cylinder of `nslices` slices with open ends, in the sector of
`N` bosons and transverse momentum `K` (in units of 2π/Ly), by DMRG with the symmetry
[`NKy`](@ref): from a random state with `init` states per sector (n, k), `sweeps` two-site sweeps
let the bonds settle at up to `χ` states, distributed over the sectors as the state needs, then
one-site DMRG converges to `tol`. Too few initial states leave DMRG in an excited state. Returns `(ψ, E)` with `E` the
energy of the MPO of [`bose_cylinder`](@ref), i.e. 2ʳ times that of the continuum Hamiltonian.
"""
function finite_groundstate(gas::BoseGas, nslices::Integer; N::Integer, K::Integer = 0, χ::Integer = 100,
                            tol::Real = 1.0e-10, sweeps::Integer = 10, maxiter::Integer = 50, init::Integer = 20,
                            verbosity::Integer = 0)
    cyl = gas.cyl
    H = bose_cylinder(NKy, gas; nslices)
    Ps = repeat(physical_spaces(cyl, NKy), nslices)
    sector(n, k) = U1Irrep(n) ⊠ U1Irrep(k)
    Vmax = Vect[NKy](sector(n, k) => init for n in 0:N for k in (-N * cyl.M):(N * cyl.M))
    ψ = FiniteMPS(randn, Float64, Ps, Vmax; right = Vect[NKy](sector(N, K) => 1))
    ψ, envs, = find_groundstate(ψ, H, DMRG2(; trscheme = truncrank(χ), tol, maxiter = sweeps, verbosity))
    ψ, envs, = find_groundstate(ψ, H, DMRG(; tol, maxiter, verbosity), envs)
    return ψ, real(expectation_value(ψ, H, envs))
end
