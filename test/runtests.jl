using wMixedBasisMPS
using Test, Random, LinearAlgebra
using MPSKit, TensorKit
import wMPS

#the same state with dense tensors: the graded and the dense MPOs must give it the same energy
function dense_mps(ψ::InfiniteMPS)
    return InfiniteMPS(map(ψ.AL) do A
        arr = convert(Array, A)
        TensorMap(arr, ℂ^size(arr, 1) ⊗ ℂ^size(arr, 2) ← ℂ^size(arr, 3))
    end)
end

#product state ⊗ᵢ |φᵢ⟩ over the sites of the cell, with φᵢ in the Fock basis
product_mps(φs) = InfiniteMPS([TensorMap(reshape(φ, 1, length(φ), 1), ℂ^1 ⊗ ℂ^length(φ) ← ℂ^1) for φ in φs])

#m[p+1, q+1] = ⟨φ|(a⁺)ᵖ aᑫ|φ⟩, built independently of wMPS and wMixedBasisMPS
function boson_moments(φ; maxpow = 2)
    a = diagm(1 => sqrt.(1:(length(φ) - 1)))
    return [dot(φ, a'^p * a^q * φ) for p in 0:maxpow, q in 0:maxpow]
end

#energy per slice of the quadratic model in a product state, written from the Hamiltonian of
#docs/01 without any MPO and without `ky`. A product state only sees the sum of the hoppings: their
#assignment to the ranges is tested by `quad_local` and by wMPS.quad_model at M = 0
function quad_product_energy(cyl, φs; μ, λ)
    K, r = wMPS.K6, cyl.r
    ms = boson_moments.(φs)
    E = sum(zip(modes(cyl), ms)) do (k, m)
        (2.0^(3r) * K[1] + 2.0^r * ((2π * k / cyl.Ly)^2 + μ)) * m[2, 2] +
            2 * 2.0^(3r) * sum(K[2:end]) * m[2, 1] * m[1, 2]
    end
    E += 2.0^r * λ * (ms[1][1, 3] + ms[1][3, 1])
    for k in 1:cyl.M
        mp, mm = ms[slot(k) + 1], ms[slot(-k) + 1]
        E += 2 * 2.0^r * λ * (mp[1, 2] * mm[1, 2] + mp[2, 1] * mm[2, 1])
    end
    return E
end

#the quadratic model from MPSKit's local-operator constructor, which gives every term its own
#virtual levels: a construction independent of `quad_cylinder`
function quad_local(symmetry, cyl; μ, λ)
    K, r, W = wMPS.K6, cyl.r, cellsize(cyl)
    Ps = physical_spaces(cyl, symmetry)
    lower(P) = diagm(1 => sqrt.(1:(dim(P) - 1)))
    two(A, B, P1, P2) = TensorMap([A[o1, i1] * B[o2, i2] for o1 in axes(A, 1), o2 in axes(B, 1),
                                   i1 in axes(A, 2), i2 in axes(B, 2)], P1 ⊗ P2 ← P1 ⊗ P2)
    terms = Pair[]
    for (i, k) in enumerate(modes(cyl))
        P = Ps[i]
        a = lower(P)
        onsite = (2.0^(3r) * K[1] + 2.0^r * (4π^2 * k^2 / cyl.Ly^2 + μ)) * a' * a
        k == 0 && (onsite += 2.0^r * λ * (a * a + a' * a'))
        push!(terms, i => TensorMap(onsite, P ← P))
        for s in 1:4
            push!(terms, (i, i + s * W) => 2.0^(3r) * K[1 + s] * (two(a', a, P, P) + two(a, a', P, P)))
        end
    end
    for k in 1:cyl.M
        i, j = slot(k) + 1, slot(-k) + 1
        ai, aj = lower(Ps[i]), lower(Ps[j])
        push!(terms, (i, j) => 2 * 2.0^r * λ * (two(ai, aj, Ps[i], Ps[j]) + two(ai', aj', Ps[i], Ps[j])))
    end
    return InfiniteMPOHamiltonian(Ps, terms...)
end

#energy of one cell from a term list alone, without any MPO: every monomial is contracted through
#the dense tensors of the state (left-canonical, so the left environment starts as the identity)
function term_energy(ψ::InfiniteMPS, terms)
    W = length(ψ)
    A = [convert(Array, ψ.AL[j]) for j in 1:W]
    ρ = [(c = convert(Array, ψ.C[j]); c * c') for j in 1:W]
    lower(d) = diagm(1 => sqrt.(1:(d - 1)))
    total = 0.0
    for (s, γ) in terms.coeffs
        last = findlast(!=(1), s)
        L = Matrix{Float64}(I, size(A[1], 1), size(A[1], 1))
        for i in 1:last
            Aj = A[mod1(i, W)]
            p, q = terms.labels[s[i]]
            a = lower(size(Aj, 2))
            O = a'^p * a^q
            Lnew = zeros(size(Aj, 3), size(Aj, 3))
            for m′ in axes(O, 1), m in axes(O, 2)
                iszero(O[m′, m]) || (Lnew .+= O[m′, m] .* (Aj[:, m′, :]' * L * Aj[:, m, :]))
            end
            L = Lnew
        end
        total += γ * tr(L * ρ[mod1(last, W)])
    end
    return total
end

const MB = wMixedBasisMPS

Random.seed!(1234)

@testset "wMixedBasisMPS" begin
    @testset "layout" begin include("test_layout.jl") end
    @testset "parameters" begin include("test_params.jl") end
    @testset "two-body calculator" begin include("test_twobody.jl") end
    @testset "references" begin include("test_reference.jl") end
    @testset "MPO" begin include("test_mpo.jl") end
    @testset "term list" begin include("test_terms.jl") end
    @testset "automaton" begin include("test_automaton.jl") end
    @testset "interacting MPO" begin include("test_hamiltonian.jl") end
    @testset "two particles" begin include("test_twoparticles.jl") end
    @testset "shifted basis" begin include("test_shifted.jl") end
    @testset "transitions" begin include("test_transitions.jl") end
    @testset "observables" begin include("test_observables.jl") end
    @testset "quadratic toy model" begin include("test_toy.jl") end
end
