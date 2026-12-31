"""
Manifold-projection (`IMAP`) assembly operators.

The constraint projector `ManifoldProjection` / `P_mul!`, its multiplier
`constraint_multiplier!` and its rebuild for a moved body `update_projection!`, the
projected viscous inverse `Ainv_IMAP!`, and the pressure-solve operators `G_mul!` /
`GT_mul!` / `B_mul!` (`B = GᵀBᴺPG`). IMAP solves for no boundary force, so there is no `Eᵀ` block in its coupling operator.

Shared haloed-field machinery is in `ops_common.jl`.
"""

# ===========================================================================
# Manifold-projection (IMAP) assembly operators
# ===========================================================================
#
# IMAP keeps the primitive-variable structure of `IBPM` but eliminates the
# immersed-boundary force: instead of solving for an `f` that enforces no-slip,
# every term that would have produced one is projected onto the constraint
# manifold `Rᵀu = 0`. This file holds that projector; the `IBPM` operators in
# `ops_ibpm.jl` are untouched.
#
# Notation. The document writes the constraint as `Rᵀu = 0`, with `Rᵀ`
# interpolating the Eulerian velocity to the Lagrangian points. In this code
# that interpolation is `E` (`interpolate_body!`) and its adjoint, the spreading
# operator, is `Eᵀ` (`regularize!`). So
#
#     R = Eᵀ,   Rᵀ = E,   RᵀR = E Eᵀ,
#
# and the projector is `P = I - Eᵀ(EEᵀ)⁻¹E`. `E` and `Eᵀ` are exact ℓ² adjoints
# (the property `test_Q` checks), so `P` is symmetric as well as idempotent.

"""
    BodySpread(cells, weights)

The operator `M⁻¹Rᵢ` for one velocity component: marker forces to grid cells. `cells` are
the linear indices of the cells the body touches, and column `c` of `weights` holds the
markers that reach `cells[c]`. Going cell by cell lets threads write without conflicts.
"""
struct BodySpread{T}
    cells::Vector{Int}
    weights::SparseMatrixCSC{T,Int}
end

# vᵢ ← vᵢ - M⁻¹Rᵢ λᵢ
function _subtract_spread!(vᵢ, S::BodySpread, λᵢ)
    (; cells, weights) = S
    rows, vals = rowvals(weights), nonzeros(weights)
    Threads.@threads :static for c in eachindex(cells)
        s = zero(eltype(λᵢ))
        @inbounds for k in nzrange(weights, c)
            s += vals[k] * λᵢ[rows[k]]
        end
        vᵢ[cells[c]] -= s
    end
    vᵢ
end

"""
    ManifoldProjection(backend, grid, reg, n_ib)

Precomputed constraint projector for the `IMAP` formulation,

    P = I - M⁻¹ R (Rᵀ M⁻¹ R)⁻¹ Rᵀ,

with `R = Eᵀ` the spreading operator and `Rᵀ = E` the interpolation to body
points (see the notation note above), and `M` the diagonal mass (cell-volume)
matrix. On a uniform `Grid` the mass is constant and drops out, leaving the
familiar `P = I - R(RᵀR)⁻¹Rᵀ`; `_mass_divide!` is a no-op there, so one
implementation serves both grids.

The mass weighting is not cosmetic. On a stretched grid the finite-volume
operators are symmetric in the *mass* inner product `⟨u,v⟩_M = uᵀMv`, not in
`ℓ²`, and it is this form of `P` that is self-adjoint there (`MP = (MP)ᵀ`) while
still satisfying `RᵀP = 0`. Note what it annihilates changes accordingly: `P`
kills `range(M⁻¹R)`, not `range(R)`.

!!! warning "Operator order"
    `P M⁻¹` is symmetric; `M⁻¹ P` is not. Anywhere the two appear together — the
    pressure operator `B = Gᵀ(P M⁻¹)G` in particular — the mass division must come
    **first** and the projection second.

`P` is never assembled. What *is* assembled is the Gram matrix `RᵀM⁻¹R`. For a **static
body** `R` never changes, so this is done once and the factorization is reused by every
[`P_mul!`](@ref) for the rest of the run. When the markers move, [`update_projection!`](@ref)
builds it again. It is cheap for two reasons:

  - `R` spreads each force component onto its own staggered grid, so the Gram matrix is
    **block diagonal**: one `n_b × n_b` matrix per component.
  - two markers interact only if their delta-function stencils overlap, so each block is
    **sparse**, with a number of nonzeros per row that does not grow with `n_b`.

`M⁻¹R` is stored as well, cell by cell, so spreading can be threaded and only touches the
cells near the body.

Note this is the whole of IMAP's body coupling: because no boundary force is an
unknown, there is no `(N·n_b)`-sized Krylov solve per step — only this one
back-substitution per projection.

!!! note "Body placement"
    The projector is applied to *haloed* velocity fields (see [`Ainv_zeros`](@ref))
    and updates their interior only, leaving the halo at zero as the homogeneous
    operators require. That is exact as long as the body's delta-function support
    lies inside the interior box, i.e. the body is not pressed against ∂D — the
    same assumption the `IBPM` regularization already makes.

# Fields
- `gram`   : the Gram matrix block of each velocity component (sparse).
- `chol`   : their sparse Cholesky factorizations.
- `spread` : `M⁻¹R` for each component, see [`BodySpread`](@ref).
- `reg`    : the regularization structure defining `E`/`Eᵀ` (held by reference).
- `λ`      : body-space scratch holding the constraint multiplier `(RᵀM⁻¹R)⁻¹Rᵀv`.
- `μ`      : one vector per component, right-hand side of the Gram solves.
- `layout` : linear indices of the haloed velocity fields, one per component.

`gram`, `chol` and `spread` depend on the marker positions and are replaced together.

CPU only.
"""
mutable struct ManifoldProjection{N,T,C,R<:Reg,Vb,L}
    gram::NTuple{N,SparseMatrixCSC{T,Int}}
    chol::C
    spread::NTuple{N,BodySpread{T}}
    const reg::R
    const λ::Vb
    const μ::NTuple{N,Vector{T}}
    const layout::L
end

function ManifoldProjection(backend, grid::AbstractGrid{N,T}, reg::Reg, n_ib) where {N,T}
    λ = KernelAbstractions.zeros(backend, SVector{N,T}, n_ib)
    layout = map(LinearIndices, Tuple(Ainv_zeros(backend, grid)))
    blocks = ntuple(i -> _body_block(layout[i], reg, grid, i, n_ib), N)
    gram = map(b -> b.gram, blocks)
    chol = map(G -> cholesky(Symmetric(G); check=false), gram)
    all(issuccess, chol) || throw(ArgumentError(_gram_error()))

    μ = ntuple(_ -> zeros(T, n_ib), N)
    ManifoldProjection(gram, chol, map(b -> b.spread, blocks), reg, λ, μ, layout)
end

_gram_error(when="") =
    "the IMAP Gram matrix Rᵀ M⁻¹ R is not positive definite$when, so the " *
    "constraint Rᵀu = 0 is degenerate. This means the body points are not " *
    "independently resolvable by the grid — usually because Δs ≪ Δx, so " *
    "neighbouring points share a delta-function stencil. Coarsen the body " *
    "discretization towards Δs ≈ Δx, or refine the grid."

"""
    update_projection!(P::ManifoldProjection, grid, xs; t=nothing)

Rebuild the projector for the marker positions `xs`: the delta-function weights (which define
`R` and `Rᵀ`), the spreading operator `M⁻¹R`, and the Gram blocks with their factorizations.
They all change together, so `P` never mixes two positions.

It only needs the positions, not where they come from. The number of markers is fixed. The
nonzero pattern of the Gram blocks changes as markers cross grid cells, so they are assembled
and factorized again, one component per task. The fill-reducing ordering is computed again
too: keeping the old one makes the factors 2.5 times larger as soon as the body moves (sphere,
`h = D/50`), and saves almost nothing.

Throws an `ArgumentError`, with the time `t` if it is given, and leaves `P` unchanged except
for the weights, if

- a marker is so close to the edge of the uniform core (of the domain, on a uniform grid) that
  its delta-function stencil reaches outside. This is checked first, before anything is modified;
- the Gram matrix is not positive definite.

# Returns
The updated `P`.
"""
function update_projection!(
    P::ManifoldProjection{N}, grid::AbstractGrid{N}, xs; t=nothing
) where {N}
    n_ib = length(P.λ)
    length(xs) == n_ib || throw(DimensionMismatch(
        "the projector has $n_ib markers, got $(length(xs)) positions"))
    _check_body_inside(grid, P.reg.delta, xs, t)

    update_weights!(P.reg, grid, xs, eachindex(xs))
    blocks = _single_blas_thread() do
        tasks = ntuple(N) do i
            Threads.@spawn begin
                b = _body_block(P.layout[i], P.reg, grid, i, n_ib)
                (; b..., chol=cholesky(Symmetric(b.gram); check=false))
            end
        end
        map(fetch, tasks)
    end
    all(b -> issuccess(b.chol), blocks) || throw(ArgumentError(_gram_error(_at_time(t))))

    P.gram = map(b -> b.gram, blocks)
    P.chol = map(b -> b.chol, blocks)
    P.spread = map(b -> b.spread, blocks)
    P
end

# The box that must contain the stencil of every marker: where the cells are uniform.
_uniform_box(grid::Grid) = (gridcorner(grid), gridcorner(grid) + grid.h * grid.n)
_uniform_box(grid::StretchedGrid) = (grid.core[:, 1], grid.core[:, 2])

_at_time(::Nothing) = ""
_at_time(t) = " at t = $t"

function _check_body_inside(grid::AbstractGrid, delta, xs, t)
    lo, hi = _uniform_box(grid)
    h = gridstep(grid)
    r = (support(delta) - 1e-6) * h             # the edge itself is allowed, up to roundoff
    ib = findfirst(x -> !(all(x .- r .>= lo) && all(x .+ r .<= hi)), xs)
    isnothing(ib) && return nothing
    region = grid isa StretchedGrid ? "the uniform core of the grid" : "the domain"
    throw(ArgumentError(
        "the body is not inside $region$(_at_time(t)): marker $ib is at $(Tuple(xs[ib])), and " *
        "IMAP needs all markers at least $(support(delta)) cells (h = $h) inside $(Tuple(lo)) – $(Tuple(hi)). " *
        "Enlarge it to contain the body, over its whole path if it moves."))
end

"""
    check_body_path(prob::IBProblem, delta, times)

Check that the body is placed where the formulation can handle it at each of the `times`, one
per step, and throw an `ArgumentError` for the first one that fails. A static body is checked
once. Only `IMAP` has a condition: every marker, with its delta-function stencil, must be
inside the uniform core of a stretched grid, or inside the domain of a uniform one.
"""
check_body_path(prob::IBProblem, delta, times) =
    _check_body_path(prob.formulation, prob.body, prob, delta, times)

_check_body_path(::AbstractFormulation, body, prob, delta, times) = nothing

function _check_body_path(::IMAP, body::AnyStaticBody, prob::IBProblem{N,T}, delta, _) where {N,T}
    points = BodyPoints{N,T}(CPU(), point_count(body))
    init_body_points!(points, body)
    _check_body_inside(prob.grid, delta, points.x, nothing)
end

function _check_body_path(
    ::IMAP, body::AbstractPrescribedBody, prob::IBProblem{N,T}, delta, times
) where {N,T}
    points = BodyPoints{N,T}(CPU(), point_count(body))
    init_body_points!(points, body)
    for (i, t) in enumerate(times)
        update_body_points!(points, body, i, t)
        _check_body_inside(prob.grid, delta, points.x, t)
    end
end

# Gram block RᵢᵀM⁻¹Rᵢ and spreading operator M⁻¹Rᵢ of component `i`. `lin` holds the linear
# indices of the haloed field. Rᵢ keeps only the interior cells that the body touches.
function _body_block(lin, reg::Reg, grid::AbstractGrid{N,T}, i, n_ib) where {N,T}
    interior = CartesianIndices(_interior_range(lin))
    stencil = CartesianIndices(axes(reg.weights)[1:N])
    offset = CartesianIndex(ntuple(_ -> support(reg.delta) + 1, N))

    # Rᵢ by columns (one per marker): the stencil is visited in the order of `lin`, so the
    # rows of each column come out sorted.
    cell, weight, colptr = Int[], T[], ones(Int, n_ib + 1)
    sizehint!(cell, n_ib * length(stencil))
    sizehint!(weight, n_ib * length(stencil))
    for ib in 1:n_ib
        I0 = CartesianIndex(Tuple(reg.I[ib, i])) - offset
        for K in stencil
            w = reg.weights[K, ib, i]
            (iszero(w) || !(I0 + K in interior)) && continue
            push!(cell, lin[I0 + K])
            push!(weight, w)
        end
        colptr[ib + 1] = length(cell) + 1
    end

    # Number the touched cells from 1, in order.
    cells = sort!(unique(cell))
    first_cell = isempty(cells) ? 1 : first(cells)
    number = zeros(Int, isempty(cells) ? 0 : last(cells) - first_cell + 1)
    for (k, c) in enumerate(cells)
        number[c - first_cell + 1] = k
    end
    for k in eachindex(cell)
        cell[k] = number[cell[k] - first_cell + 1]
    end

    R = SparseMatrixCSC(length(cells), n_ib, colptr, cell, weight)
    cart = CartesianIndices(lin)
    m⁻¹ = T[_inverse_mass(grid, i, cart[c]) for c in cells]
    MRt = copy(transpose(R)) * Diagonal(m⁻¹)
    (; gram=MRt * R, spread=BodySpread(cells, MRt))
end

_inverse_mass(::AbstractGrid{N,T}, i, I) where {N,T} = one(T)
_inverse_mass(grid::StretchedGrid, i, I) = 1 / mass(grid, i, I)

"""
    constraint_multiplier!(λ, P::ManifoldProjection, v, [w])

Compute the constraint multiplier

    λ = (RᵀM⁻¹R)⁻¹ (Rᵀ v - w)

in place — the body-space half of the projection [`P_mul!`](@ref), which removes
`M⁻¹R λ` from `v`. `w` is the target velocity at the markers, zero if it is not given.

Exposed separately because `λ` is not just an implementation detail of `P`: it is
the **boundary force** IMAP never solves for. Every projection discards exactly
the part of the momentum an explicit boundary force would have supplied, so these
multipliers recover `f̃` for free — see `recover_force!`.

# Returns
The updated body-space vector `λ`.
"""
function constraint_multiplier!(λ, P::ManifoldProjection, v, w=nothing)
    interpolate_body!(λ, P.reg, v)                  # λ = Rᵀ v
    isnothing(w) || (λ .-= w)                       # λ = Rᵀ v - w
    _single_blas_thread() do                        # one component per Julia thread
        Threads.@threads :static for i in eachindex(P.μ)
            P.μ[i] .= getindex.(λ, i)
            P.μ[i] .= P.chol[i] \ P.μ[i]            # μᵢ = (RᵢᵀM⁻¹Rᵢ)⁻¹ λᵢ
        end
    end
    λ .= SVector.(P.μ...)
end

"""
    P_mul!(v, P::ManifoldProjection, [w])

Apply the constraint projection `v ← P v` in place, matrix-free:

    P v = v - M⁻¹R (RᵀM⁻¹R)⁻¹ Rᵀ v

With a target velocity `w` at the markers, `v` is projected onto `Rᵀv = w` instead of
`Rᵀv = 0`, for the same cost:

    v ← v - M⁻¹R (RᵀM⁻¹R)⁻¹ (Rᵀ v - w)

which is `P v` plus the field `M⁻¹R (RᵀM⁻¹R)⁻¹ w`. This is how the velocity of a moving body
is imposed. Evaluated right-to-left as
[`interpolate_body!`](@ref) → sparse Cholesky solve per component → spread and subtract.
Only the cells near the body are read or written.

`v` is a haloed velocity field ([`Ainv_zeros`](@ref)); only its interior is
modified, so a zero halo stays zero.

On return `P.λ` holds the multiplier `(RᵀM⁻¹R)⁻¹(Rᵀv - w)` that was removed — the caller
may read it (it is overwritten by the next projection), which is how
`recover_force!` gets the boundary force without extra work.

# Returns
The projected field `v`.
"""
function P_mul!(v, P::ManifoldProjection, w=nothing)
    constraint_multiplier!(P.λ, P, v, w)            # λ = (Rᵀ M⁻¹ R)⁻¹ (Rᵀ v - w), also in P.μ
    for i in eachindex(v)
        _subtract_spread!(v[i], P.spread[i], P.μ[i])    # v ← v - M⁻¹ R λ
    end
    v
end

"""
    Ainv_IMAP!(y, x, term, tmp, proj; a, dt, n_taylor, h)

Apply the projected viscous inverse `y = Bᴺ x` in place — the `IMAP` counterpart
of [`Ainv!`](@ref).

IMAP's implicit viscous operator carries the constraint projection,

    A = (1/Δt) I - (1/2Re) P L,     a = Δt/(2Re),

so the same truncated Neumann series as `IBPM` applies with `L` replaced by `P L`:

    Bᴺ = Δt Σ_{k=0}^{n_taylor-1} (a P L)ᵏ  ≈  A⁻¹.

Everything the `IBPM` [`Ainv!`](@ref) docstring says about the series — Horner
accumulation, and the convergence bound on `Δt` — applies unchanged.

The bound is worth stating sharply, since `Ainv!`'s docstring gives it loosely.
The series converges iff `ρ(a·PLP) < 1`, and with the standard second-order
Laplacian (eigenvalues spanning `[-4N/h², 0]`) that is

    a/h² < 1/(4N)   ⟺   νΔt/Δx² < 1/(2N)   ⟺   Δt < Re·h²/(2N),

i.e. `a/h² < 0.125` in 2D and `< 0.083` in 3D — *not* the `a/h² ≲ 1` quoted there,
which is loose by a factor of `4N`. (Verified numerically: `ρ(aL)` measures
`4N·a/h²` to three digits.) Exceeding it does not blow up: for odd `n_taylor` the
pressure operator is still SPD, so the solve runs — but it stops approximating
`A⁻¹`, and past the bound *more* Taylor terms make it worse, not better.

`P L` is not symmetric, so neither is this series, but the pressure operator built from it is
(see [`IMAPCoupling`](@ref)).

# Arguments
- `y`: output field (modified in-place).
- `x`: input field.
- `term`, `tmp`: scratch fields, same shape as `y`.
- `proj`: the [`ManifoldProjection`](@ref).
- `a`, `dt`, `n_taylor`, `h`: as in [`Ainv!`](@ref) (keywords).

# Returns
The updated field `y`.
"""
function Ainv_IMAP!(y, x, term, tmp, proj; a, dt, n_taylor, h)
    for i in eachindex(y)
        _set!(y[i], x[i])       # k = 0 term — the leading I of A⁻¹, never projected
        _set!(term[i], x[i])
    end

    for _ in 2:n_taylor
        _apply_aL!(tmp, term, a, h)     # tmp = a L term
        P_mul!(tmp, proj)               # tmp = a P L term
        for i in eachindex(y)
            _set!(term[i], tmp[i])      # advance the running term
            backend = get_backend(y[i])
            let yi = y[i], ti = term[i]
                @loop backend (I in CartesianIndices(yi)) yi[I] += ti[I]
            end
        end
    end
    for i in eachindex(y)
        backend = get_backend(y[i])
        let yi = y[i]
            @loop backend (I in CartesianIndices(yi)) yi[I] *= dt
        end
    end
    y
end

"""
    G_mul!(q, φ; h)

Apply the `IMAP` coupling operator to the Lagrange multiplier `λ = φ`, in place:

    q = G φ

This is the `IBPM` [`Q_mul!`](@ref) with the `Eᵀ f_tilde` block deleted — IMAP
solves for no boundary force, so the multiplier is the pressure alone and the
coupling operator is just the discrete gradient.

!!! note
    Unlike `Q_mul!`, this must zero `q` itself. `Q_mul!` gets that for free from
    [`regularize!`](@ref), which clears its whole output (halo included) before
    accumulating; with the force block gone there is nothing to do it, and the
    homogeneous operators downstream require a zero halo.

# Returns
The updated field `q`.
"""
function G_mul!(q, φ; h)
    for i in eachindex(q)
        qᵢ = q[i]
        backend = get_backend(qᵢ)
        fill!(qᵢ, 0)                                    # incl. the halo
        R = CartesianIndices(_interior_range(qᵢ))
        @loop backend (I in R) qᵢ[I] = gradient(i, φ, I; h)
    end
    q
end

"""
    GT_mul!(φ, q; h)

Apply the transpose `IMAP` coupling operator to a velocity field, in place:

    Gᵀ q = -D q

the `IBPM` [`QT_mul!`](@ref) without the `E q` block. As there, `G = -Dᵀ` holds
exactly on the staggered grid, so the negated divergence *is* the transpose, and
`q`'s zero boundary/halo values make `divergence!` over all cells return exactly
the interior part of `D q`.

# Returns
The updated field `φ`.
"""
function GT_mul!(φ, q; h)
    divergence!(φ, q; h)                                # φ = D q
    backend = get_backend(φ)
    @loop backend (I in CartesianIndices(φ)) φ[I] = -φ[I]   # Gᵀ = -D
    φ
end

"""
    B_mul!(φ_out, φ, proj, work, ::IMAP; h, a, dt, n_taylor)

Apply the `IMAP` pressure-solve left-hand side, in place — matrix-free:

    B φ = Gᵀ Bᴺ G φ

the counterpart of the `IBPM` modified-Poisson operator [`B_mul!`](@ref) with the
boundary-force block removed. Two consequences follow from that removal:

  - **It is grid-sized.** `IBPM`'s `B` acts on `λ = (φ, f_tilde)` and is
    `(#cells + N·n_b)` square; this one acts on the pressure alone. IMAP's
    body-sized work is instead the one-off Cholesky inside
    [`ManifoldProjection`](@ref).
  - **It is a discrete Poisson operator**, not a coupled system — but with the
    *projected* viscous inverse [`Ainv_IMAP!`](@ref) in the middle, which is where
    the immersed body enters.

Applied as [`G_mul!`](@ref) → [`Ainv_IMAP!`](@ref) → [`GT_mul!`](@ref); nothing is
assembled.

# Why the gradient is projected

The pressure gradient is projected like every other term of the momentum
equation. This matters: leaving `G φ` unprojected does not preserve no-slip,
because applying `Rᵀ` to the momentum equation then leaves

    Rᵀu^{n+1} = Rᵀuⁿ - Δt RᵀG p^{n+1}

and at an impulsive start `p ~ O(1/Δt)`, so that drift is `O(1)` *independent of
Δt* — measured at `‖Rᵀu‖ ≈ 0.9` after a single step from an exactly-projected
initial condition, i.e. refining `Δt` cannot fix it. Projecting kills the term
outright (`RᵀP = 0`), giving `Rᵀu^{n+1} = Rᵀuⁿ` to roundoff.

It costs nothing in structure: with `P` on the right the operator is symmetric positive
semi-definite, so CG still applies (see [`IMAPCoupling`](@ref)).

# Returns
The updated field `φ_out`.
"""
function B_mul!(φ_out, φ, proj, work, ::IMAP; h, a, dt, n_taylor)
    G_mul!(work.q, φ; h)                                        # q = G φ
    P_mul!(work.q, proj)                                        # q = P G φ
    Ainv_IMAP!(work.y, work.q, work.term, work.tmp, proj; a, dt, n_taylor, h)
    GT_mul!(φ_out, work.y; h)                                   # out = Gᵀ Bᴺ P G φ
    φ_out
end

# ===========================================================================
# Manifold-projection (IMAP) assembly — StretchedGrid methods
# ===========================================================================
#
# Parallel to the uniform methods above, but mass-weighted. Two things differ,
# and both follow from the viscous term being treated *explicitly* on a stretched
# grid (see the `viscous` field of `IMAPCoupling`):
#
#   * `A = (1/Δt)M` exactly, so `Bᴺ = Δt M⁻¹` — there is no Neumann series here,
#     and hence no `a` or `n_taylor` to pass. That is why these
#     methods take only `dt`.
#   * The composition is `Gᵀ(P M⁻¹)G`: mass division first, projection second.
#     In general `P M⁻¹` is symmetric while `M⁻¹ P` is not, so this order is the
#     correct one — though see the note on `B_mul!` for why the distinction does
#     not currently bite.
#
# What the mass weighting does change is large: the `M⁻¹` in the middle acts on
# the whole field, where the cell volume varies by ~80x across a Case-A mesh, and
# it alters `B` by more than an order of magnitude. It is the projector that
# reduces to its uniform form here, not the operator around it.

"""
    G_mul!(q, φ, grid::StretchedGrid)

`StretchedGrid` method of the `IMAP` coupling operator: `q = G φ` with the
mass-weighted gradient. As in the uniform method, `q` is zeroed first — including
its halo — since no spreading operator does it here.
"""
function G_mul!(q, φ, grid::StretchedGrid)
    for i in eachindex(q)
        qᵢ = q[i]
        backend = get_backend(qᵢ)
        fill!(qᵢ, 0)
        R = CartesianIndices(_interior_range(qᵢ))
        @loop backend (I in R) qᵢ[I] = gradient(i, φ, I, grid)
    end
    q
end

"""
    GT_mul!(φ, q, grid::StretchedGrid)

`StretchedGrid` method of the transpose coupling operator: `Gᵀq = -D q` with the
mass-weighted divergence, for which `D = -Gᵀ` holds exactly as on a uniform grid.
"""
function GT_mul!(φ, q, grid::StretchedGrid)
    divergence!(φ, q, grid)
    backend = get_backend(φ)
    @loop backend (I in CartesianIndices(φ)) φ[I] = -φ[I]
    φ
end

"""
    B_mul!(φ_out, φ, proj, work, ::IMAP, grid::StretchedGrid; dt)

`StretchedGrid` method of the `IMAP` pressure-solve left-hand side:

    B φ = Δt · Gᵀ (P M⁻¹) G φ = Δt · (Pᵀ G)ᵀ M⁻¹ (Pᵀ G) φ

Symmetric positive semi-definite, and provably so: with
`P = I - M⁻¹R(RᵀM⁻¹R)⁻¹Rᵀ`,

    P M⁻¹ = M⁻¹ - M⁻¹R(RᵀM⁻¹R)⁻¹RᵀM⁻¹ = M^{-1/2}(I - Π)M^{-1/2},

a congruence of the orthogonal projector `Π` onto `range(M^{-1/2}R)`. So `B` is a
congruence of a projector: symmetric, positive semi-definite, and solvable by
pinned CG exactly as in the uniform case. No Neumann series is involved, so —
unlike the uniform operator — this one carries no truncation error at all.

!!! note "Order, and why it does not currently bite"
    `P M⁻¹` is symmetric and `M⁻¹ P` is not *in general*, so the mass division is
    written first. But for a body confined to the uniform core — which IMAP
    requires — the two coincide **exactly** (measured: they agree to `2e-16`, and
    both are symmetric to `1e-15`). `R` and `Rᵀ` are supported only where `M = 1`,
    so the mass commutes straight past them, exactly as it makes the Gram matrix
    reduce to its uniform form. The ordering here is therefore insurance: correct
    in general, and it stays correct if the uniform-core assumption is relaxed.
"""
function B_mul!(φ_out, φ, proj, work, ::IMAP, grid::StretchedGrid; dt)
    G_mul!(work.q, φ, grid)                 # q = G φ
    _mass_divide!(work.q, grid)             # q = M⁻¹ G φ      ← mass first,
    P_mul!(work.q, proj)                    # q = P M⁻¹ G φ    ← projection second
    GT_mul!(φ_out, work.q, grid)            # out = Gᵀ P M⁻¹ G φ
    backend = get_backend(φ_out)
    @loop backend (I in CartesianIndices(φ_out)) φ_out[I] *= dt
    φ_out
end
