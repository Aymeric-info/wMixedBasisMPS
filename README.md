# wMixedBasisMPS

Mixed-basis MPS for the ground state of the 2D Bose gas with contact repulsion on an infinite cylinder: Daubechies scaling functions (wavelet MPS) in x, plane waves in y.

Part of the [BoseGas2D](https://github.com/Aymeric-info/BoseGas2D) workspace, where it is included as a git submodule. It builds on the 1D package [wMPS](https://github.com/mollykaplan/wMPS). Shared conventions and reference values are in the workspace's `docs/` folder.

## Status

The pipeline of the workspace's roadmap (`docs/06`, steps E0 to E9) is in place, each brick checked against an exact reference. The physics model is defined by the 2D scattering length `a`; the bare coupling is computed for each truncation.

- `Cylinder` and the chain layout: one site per mode (n, k), one slice of W = 2M+1 sites per unit cell in the order (0, +1, -1, +2, -2, …), physical spaces graded by the transverse momentum K_y (`src/layout.jl`)
- `BoseGas`, `calibrate`, `coupling_1d`: the gas of scattering length `a` on a cylinder and its bare coupling from the exact two-body T-matrix of the projected contact, with the recipes R1, first order and R1′ of `docs/02` (`src/params.jl`, `src/twobody.jl`)
- `cylinder_terms`, `slice_automaton`, `bose_cylinder`: the term list of the projected Hamiltonian, its exact slice-graded automaton (bond dimension 45 + 128M for D6; 84, 375, 681 at M = 0, 1, 2 for D8) and the certified MPO, infinite or on a finite cylinder, with the symmetries K_y, (N, K_y) or none, and an optional shifted Fock basis for the k = 0 mode (`src/terms.jl`, `src/automaton.jl`, `src/hamiltonian.jl`)
- `groundstate`, `finite_groundstate`, `measure`: VUMPS → bond expansions → L-BFGS for infinite cylinders, DMRG in a sector (N, K_y) for finite ones, and the observables (grand potential, density, occupations per mode, condensate, entropies, K_y-resolved Schmidt weights, g1) (`src/groundstate.jl`, `src/observables.jl`)
- `grow_modes`, `refine_x`, `seed_sectors`: exact embeddings into a larger M and into a finer resolution (the wavelet circuit of wMPS, with transpositions between the transverse modes at M ≥ 1), and the K_y sectors a grown state needs (`src/transitions.jl`)
- references that use no MPS: `lieb_liniger` (Yang-Yang), `lieb_liniger_box`, `mora_castin`, `bogoliubov`, `ed_groundstate` (exact diagonalisation of the term list at fixed N) (`src/reference.jl`, `src/ed.jl`)
- `jordan_mpo`, `quad_cylinder`, `quad_energy`: the quadratic toy model H = ∫d²x [∇ψ⁺·∇ψ + μψ⁺ψ + λ(ψψ + ψ⁺ψ⁺)] and its exact Bogoliubov solution (`src/mpo.jl`, `src/toy.jl`)

## Installation

The package needs the `dense-blas` branch of [AntoineTilloy/MPSKit.jl](https://github.com/AntoineTilloy/MPSKit.jl) and a checkout of wMPS next to it (`../wMPS`), as in the BoseGas2D workspace. Both are declared in the `[sources]` section of `Project.toml` (Julia ≥ 1.11):

```bash
julia --project=wMixedBasisMPS -e 'using Pkg; Pkg.instantiate()'
```

## Example

```julia
using wMixedBasisMPS, MPSKit, TensorKit

cyl = Cylinder(; Ly=2.0, M=1, r=2, d0=6, dk=3)   #circumference 2ξ, modes k = 0, ±1, Δx = ξ/4
gas = BoseGas(cyl; μ=1.0, a=0.0173)              #scattering length in, bare coupling out (recipe R1′)
gas.c                                            #2.75
H = bose_cylinder(gas)                           #certified MPO with the K_y symmetry, cell of 3 sites
ψ0 = random_mps(cyl, U1Irrep, ky_space(4, 2, 1)) #4 states of charge 0, 2 of each ±1, 1 of each ±2
ψ, envs = groundstate(ψ0, H; expansions=3)
obs = measure(ψ, H, envs, gas)
obs.Ω, obs.n                                     #grand potential per unit area and density
mora_castin(gas.μ, gas.a)                        #the 2D equation of state, for the infinite plane
```

The coupling belongs to the truncation: after `grow_modes` or `refine_x`, or for any other (r, M, Ly), call `recalibrate(gas, cyl′)`. See `examples/toy_groundstate.jl` for a full run of the toy model, with the growth of the K_y sectors, and the workspace's `notebooks/` for the studies.

## Conventions

As in wMPS: ħ = 2m = 1, Δx = 2⁻ʳ, and every Hamiltonian is multiplied by 2ʳ, so that the energy of one slice is an energy per unit length of cylinder (divide by `Ly` for an energy per unit area). All tensors are real (`Float64`). With `U1Irrep` the charge is the transverse momentum in units of 2π/Ly, not the particle number: a site of mode k with m bosons carries m·k.

## Tests

```bash
julia --project=wMixedBasisMPS -e 'using Pkg; Pkg.test()'
```

About 15 minutes, almost all of it compilation. Every brick has its exact reference: the two-body calculator against the constants of the design notes (Mora-Castin lattice constant, β, the plane table), the term list against `wMPS.LL_terms` and a continuum quadrature, the automaton against its residual and the structural ranks, the MPO against a term-by-term evaluation and exact diagonalisation of finite cylinders, two-particle energies against the Bethe ansatz, the toy model against its Bogoliubov solution.
