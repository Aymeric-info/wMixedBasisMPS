################################################################################################
#Cylinder and chain layout
################################################################################################

"""
    Cylinder(; Ly, M, r, d0, dk=d0)

Mixed basis on the infinite cylinder R × [0, Ly]: Daubechies scaling functions at resolution `r`
in x (Δx = 2⁻ʳ) and plane waves e_k(y) = e^{2iπky/Ly}/√Ly, |k| ≤ M, in y. The mode (n, k) is one
site of the chain, with `d0` Fock states (occupations 0..d0-1) for k = 0 and `dk` for k ≠ 0.

The unit cell is one slice, i.e. the W = 2M+1 modes at the same position n, in the order
(0, +1, -1, +2, -2, …) of [`modes`](@ref), which keeps the pairs (k, -k) adjacent.
"""
struct Cylinder
    Ly::Float64
    M::Int
    r::Int
    d0::Int
    dk::Int
    function Cylinder(Ly, M, r, d0, dk)
        Ly > 0 || throw(ArgumentError("Ly must be positive, got $Ly"))
        M >= 0 || throw(ArgumentError("M must be non-negative, got $M"))
        min(d0, dk) >= 2 || throw(ArgumentError("local dimensions must be at least 2"))
        return new(Ly, M, r, d0, dk)
    end
end
Cylinder(; Ly, M, r, d0, dk = d0) = Cylinder(Ly, M, r, d0, dk)

"""
    cellsize(cyl)

Number of sites W = 2M+1 of the unit cell (one slice).
"""
cellsize(cyl::Cylinder) = 2 * cyl.M + 1

"""
    slot(k)

Position of the transverse mode `k` inside its slice, counted from 0: slot(0) = 0,
slot(k > 0) = 2k-1, slot(k < 0) = 2|k|. The mode (n, k) sits at chain position W·n + slot(k).
"""
slot(k::Integer) = k > 0 ? 2k - 1 : -2k

"""
    modes(cyl)

Transverse modes of the sites of the unit cell, in chain order: (0, +1, -1, …, +M, -M).
"""
modes(cyl::Cylinder) = [isodd(s) ? (s + 1) ÷ 2 : -(s ÷ 2) for s in 0:(2 * cyl.M)]

"""
    ky(cyl, k)

Transverse momentum 2πk/Ly of the mode `k`.
"""
ky(cyl::Cylinder, k::Integer) = 2π * k / cyl.Ly

"""
    localdim(cyl, k)

Number of Fock states kept on a site of transverse mode `k`.
"""
localdim(cyl::Cylinder, k::Integer) = k == 0 ? cyl.d0 : cyl.dk

"""
    mode_space(symmetry, k, d)

Physical space of a site of transverse mode `k` with `d` Fock states. With `symmetry = U1Irrep`
the charge is the transverse momentum K_y in units of 2π/Ly: the state with m bosons carries
m·k. The k = 0 site is neutral, so the particle number is not constrained. With `Trivial` it is
`ℂ^d`. In both cases the basis is the Fock basis in the order m = 0, 1, …, d-1.
"""
mode_space(::Type{Trivial}, k::Integer, d::Integer) = ℂ^d
mode_space(::Type{U1Irrep}, k::Integer, d::Integer) =
    k == 0 ? U1Space(0 => d) : U1Space(m * k => 1 for m in 0:(d - 1))

"""
    physical_spaces(cyl, symmetry=U1Irrep)

Physical spaces of the W sites of the unit cell, in chain order (see [`mode_space`](@ref)).
"""
physical_spaces(cyl::Cylinder, symmetry::Type{<:Sector} = U1Irrep) =
    [mode_space(symmetry, k, localdim(cyl, k)) for k in modes(cyl)]
