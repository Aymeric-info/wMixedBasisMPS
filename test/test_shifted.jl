#step E8 of docs/06: shifted Fock basis of the k = 0 mode (docs/04)

@testset "local operators" begin
    labels = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2)]
    #without shift: the alphabet of wMPS
    all_labels, ops, = wMPS.boson_alphabet(Float64, 3, 2, 2)
    @test MB.local_operators(4, all_labels) ≈ ops
    #(b⁺ + α)ᵖ (b + α)ᑫ is the compression of the displaced operator: on d states it equals the
    #top-left block of the same product on many more states
    α = 0.7
    small, big = MB.local_operators(5, labels; α), MB.local_operators(40, labels; α)
    @test all(s ≈ b[1:5, 1:5] for (s, b) in zip(small, big))
    #the trap of docs/04: n(n-1) from the truncated number matrix is another operator
    n = small[4]
    @test !(n * n - n ≈ small[5])
    #on one state the operators are their coherent-state values
    @test MB.local_operators(1, labels; α) ≈ [fill(α^(p + q), 1, 1) for (p, q) in labels]
end

@testset "(χ, d) = (1, 1) at α_GP is Gross-Pitaevskii, M = $M" for M in 0:1
    gas = BoseGas(Cylinder(; Ly = 3.0, M, r = 2, d0 = 1, dk = 1); μ = 1.3, c = 2.4)
    gp = gross_pitaevskii(gas)
    V = U1Space(0 => 1)
    ψ = InfiniteMPS([TensorMap(ones(1, 1, 1), V ⊗ P ← V) for P in physical_spaces(gas.cyl)])
    E(α) = expectation_value(ψ, bose_cylinder(gas; α)) / gas.cyl.Ly
    #-μ²/4c to machine precision, i.e. to the round-off of the kinetic terms 2³ʳK α², which cancel
    @test E(gp.α) ≈ gp.Ω rtol = 1e-11
    @test E(gp.α) < min(E(0.9 * gp.α), E(1.1 * gp.α))
    @test E(0.0) == 0
end

@testset "the shift is a change of basis" begin
    #the same state written in the two bases has the same energy and observables: a coherent
    #state of amplitude α on the k = 0 sites is the vacuum of the shifted basis. In the unshifted
    #basis it is truncated to d0 states, so the agreement is that of the Fock tail
    cyl = Cylinder(; Ly = 3.0, M = 1, r = 1, d0 = 30, dk = 3)
    gas = BoseGas(cyl; μ = 1.3, c = 2.4)
    α = 0.8
    coherent = [exp(-α^2 / 2) * α^m / sqrt(factorial(big(m))) for m in 0:29]
    V = U1Space(0 => 1)
    Ps = physical_spaces(cyl)
    tensors(φ0) = [TensorMap(reshape(Float64.(i == 1 ? φ0 : [1; zeros(dim(P) - 1)]), 1, :, 1), V ⊗ P ← V) for (i, P) in enumerate(Ps)]
    ψcoh, ψvac = InfiniteMPS(tensors(coherent)), InfiniteMPS(tensors([1; zeros(29)]))
    H, Hα = bose_cylinder(gas), bose_cylinder(gas; α)
    @test expectation_value(ψcoh, H) ≈ expectation_value(ψvac, Hα) rtol = 1e-10
    @test occupations(ψcoh, cyl) ≈ occupations(ψvac, cyl; α) atol = 1e-10
    @test condensate_amplitude(ψcoh, cyl) ≈ α atol = 1e-10
    @test condensate_amplitude(ψvac, cyl; α) ≈ α
    @test_throws ArgumentError bose_cylinder(NKy, gas; α)
end
