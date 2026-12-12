@testset "mode order (0, +1, -1, …)" begin
    cyl = Cylinder(; Ly = 4.0, M = 2, r = 1, d0 = 6, dk = 3)
    @test cellsize(cyl) == 5
    @test modes(cyl) == [0, 1, -1, 2, -2]
    @test slot.(modes(cyl)) == 0:4
    @test ky(cyl, -2) ≈ -π
    @test ky(Cylinder(; Ly = 3.7, M = 3, r = 0, d0 = 2), 3) ≈ 6π / 3.7
    @test localdim.(Ref(cyl), modes(cyl)) == [6, 3, 3, 3, 3]
    @test modes(Cylinder(; Ly = 1.0, M = 0, r = 0, d0 = 2)) == [0]
    @test_throws ArgumentError Cylinder(; Ly = 0.0, M = 1, r = 0, d0 = 2)
    @test_throws ArgumentError Cylinder(; Ly = 1.0, M = -1, r = 0, d0 = 2)
    #one Fock state per site is allowed: the product state of the shifted basis (docs/04)
    @test Cylinder(; Ly = 1.0, M = 1, r = 0, d0 = 1).dk == 1
    @test_throws ArgumentError Cylinder(; Ly = 1.0, M = 1, r = 0, d0 = 0)
end

@testset "physical spaces" begin
    cyl = Cylinder(; Ly = 4.0, M = 2, r = 1, d0 = 6, dk = 3)
    @test physical_spaces(cyl, Trivial) == [ℂ^6, ℂ^3, ℂ^3, ℂ^3, ℂ^3]
    Ps = physical_spaces(cyl, U1Irrep)
    @test Ps[1] == U1Space(0 => 6)
    @test Ps[2] == U1Space(0 => 1, 1 => 1, 2 => 1)
    @test Ps[5] == U1Space(0 => 1, -2 => 1, -4 => 1)
    @test dim.(Ps) == [6, 3, 3, 3, 3]
    #the dense basis of a graded space follows its sectors: this is the Fock order for both signs of k
    @test all(P -> issorted([abs(c.charge) for c in sectors(P)]), Ps)
end
