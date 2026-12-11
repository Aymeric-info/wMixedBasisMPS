# wMixedBasisMPS

Mixed-basis MPS for the ground state of the 2D Bose gas with contact repulsion on an infinite cylinder: Daubechies scaling functions (wavelet MPS) in x, plane waves in y.

Part of the [BoseGas2D](https://github.com/Aymeric-info/BoseGas2D) workspace, where it is included as a git submodule. It builds on the 1D package [wMPS](https://github.com/mollykaplan/wMPS). Shared conventions and reference values are in the workspace's `docs/` folder.

## Status

First version: the machinery is in place and is checked on a quadratic toy model that is exactly solvable at every truncation. The interacting gas (quartic terms, calibration of the coupling from the scattering length) is not implemented yet.

- `Cylinder` and the chain layout: one site per mode (n, k), one slice of W = 2M+1 sites per unit cell in the order (0, +1, -1, +2, -2, …), physical spaces graded by the transverse momentum K_y (`src/layout.jl`)
- `jordan_mpo`: an `InfiniteMPOHamiltonian` with a cell of several sites, heterogeneous physical spaces and K_y charges on the virtual levels, from one Jordan form matrix per site (`src/mpo.jl`)
- `quad_cylinder`, `quad_energy`, `quad_occupation`: the quadratic model H = ∫d²x [∇ψ⁺·∇ψ + μψ⁺ψ + λ(ψψ + ψ⁺ψ⁺)] in the mixed basis, and its exact Bogoliubov solution (`src/toy.jl`)
- `ky_space`, `random_mps`, `groundstate`, `occupations`: initial states and ground state search (`src/groundstate.jl`)

## Installation

The package needs the `dense-blas` branch of [AntoineTilloy/MPSKit.jl](https://github.com/AntoineTilloy/MPSKit.jl) and a checkout of wMPS next to it (`../wMPS`), as in the BoseGas2D workspace. Both are declared in the `[sources]` section of `Project.toml` (Julia ≥ 1.11):

```bash
julia --project=wMixedBasisMPS -e 'using Pkg; Pkg.instantiate()'
```

## Example

```julia
using wMixedBasisMPS, MPSKit, TensorKit

cyl = Cylinder(; Ly=4.0, M=1, r=1, d0=7, dk=4)  #cylinder of circumference 4, modes k = 0, ±1, Δx = 1/2
H = quad_cylinder(cyl; μ=2.0, λ=0.5)             #MPO with the K_y symmetry, cell of 3 sites
ψ0 = random_mps(cyl, U1Irrep, ky_space(4, 2, 1)) #4 states of charge 0, 2 of each ±1, 1 of each ±2
ψ, envs = groundstate(ψ0, H)
expectation_value(ψ, H, envs)                    #energy per slice (the sum over the cell)
quad_energy(cyl; μ=2.0, λ=0.5)                   #exact value, without Fock truncation
```

See `examples/toy_groundstate.jl` for the full run, with the growth of the K_y sectors.

## Conventions

As in wMPS: ħ = 2m = 1, Δx = 2⁻ʳ, and every Hamiltonian is multiplied by 2ʳ, so that the energy of one slice is an energy per unit length of cylinder (divide by `Ly` for an energy per unit area). All tensors are real (`Float64`). With `U1Irrep` the charge is the transverse momentum in units of 2π/Ly, not the particle number: a site of mode k with m bosons carries m·k.

## Tests

```bash
julia --project=wMixedBasisMPS -e 'using Pkg; Pkg.test()'
```

The MPO of the toy model is checked against three independent constructions (`wMPS.quad_model` at M = 0, MPSKit's local-operator constructor, and a product-state formula written from the Hamiltonian), and its ground state against the exact energy, occupations and entanglement entropies.
