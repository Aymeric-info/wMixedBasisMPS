#Ground state of the quadratic toy model on a cylinder, compared with its exact solution.
#  julia --project=examples examples/toy_groundstate.jl
using wMixedBasisMPS
using MPSKit, TensorKit
using Printf, Random

Random.seed!(1)

################# Parameters ###################
μ, λ = 2.0, 0.5   #the model is stable for μ > 2|λ|
cyl = Cylinder(; Ly=4.0, M=1, r=1, d0=9, dk=5)
expansions = 6    #rounds of bond expansion, 6 states per bond each

################# Ground state ###################
H = quad_cylinder(cyl; μ, λ)                     #K_y symmetric MPO, cell of W = 2M+1 sites
ψ0 = random_mps(cyl, U1Irrep, ky_space(4, 2, 1)) #small, the expansions open the sectors they need
walltime = @elapsed ((ψ, envs) = groundstate(ψ0, H; expansions, verbosity=2))

################# Comparison with the exact solution ###################
E = expectation_value(ψ, H, envs) #energy per slice: the sum over the sites of the cell
Eexact = quad_energy(cyl; μ, λ)   #without Fock truncation, so E > Eexact
S = entropy(ψ)                    #S[i]: bond to the right of site i, S[end]: between two slices
χ = [dim(left_virtualspace(ψ, i)) for i in 1:length(ψ)]

@printf("energy per slice %.12f, exact %.12f, difference %.2e\n", E, Eexact, E - Eexact)
@printf("energy per area  %.12f\n", E / cyl.Ly)
for (k, n) in zip(modes(cyl), occupations(ψ))
    @printf("occupation of k = %+d: %.3e, exact %.3e\n", k, n, quad_occupation(cyl, k; μ, λ))
end
println("entropy per bond: ", round.(S; digits=6))
for i in 1:length(ψ)
    println("virtual space left of site $i (k = $(modes(cyl)[i])): ", left_virtualspace(ψ, i))
end

occ = join((@sprintf("%.6e", n) for n in occupations(ψ)), ",")
@printf("RUNLOG model=quad mu=%g lambda=%g Ly=%g M=%d r=%d wavelet=D6 d0=%d dk=%d chi=%d symmetry=Ky expansions=%d E=%.12f E_exact=%.12f err=%.3e E_area=%.12f occ=%s S_slice=%.6f S_max=%.6f walltime=%.1f\n",
        μ, λ, cyl.Ly, cyl.M, cyl.r, cyl.d0, cyl.dk, maximum(χ), expansions, E, Eexact, E - Eexact,
        E / cyl.Ly, occ, S[end], maximum(S), walltime)
