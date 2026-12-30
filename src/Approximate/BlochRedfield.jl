module BlochRedfield

using OrdinaryDiffEq
using LinearAlgebra
using ..SpectralDensities, ..Utilities

"""
    get_Rtensor(eigvals, eigvecs, Jw::AbstractVector{<:SpectralDensities.SpectralDensity}, svec::AbstractVector{Matrix{ComplexF64}}, β::Real)
Calculates the Bloch-Redfield R tensor given the eigenvalues, `eigvals`, and eigenvectors, `eigvecs`, of the system Hamiltonian, an inverse temperature `β`, and a number of baths specified by their spectral densities, `Jw`, and the operator through which they interact, `svec`.
"""
function get_Rtensor(eigvals, eigvecs, Jw::AbstractVector{<:SpectralDensities.SpectralDensity}, svec::AbstractVector{Matrix{ComplexF64}}, β::Real)
    sdim = size(eigvecs, 1)
    R = zeros(ComplexF64, sdim, sdim, sdim, sdim)
    ω = eigvals .- eigvals'
    Γ = zeros(ComplexF64, sdim, sdim, sdim, sdim)
    @inbounds begin
        for (A, J) in zip(svec, Jw)
            A_eig = eigvecs' * A * eigvecs
            Λω = [SpectralDensities.one_sided_spectrum(J, ω[d, c], β) for d in 1:sdim, c in 1:sdim]
            for a in axes(Γ, 1), b in axes(Γ, 2), c in axes(Γ, 3), d in axes(Γ, 4)
                Γ[a, b, c, d] += A_eig[a, b] * A_eig[c, d] * Λω[d, c]
            end
        end
        for a = 1:sdim, b = 1:sdim, c = 1:sdim, d = 1:sdim
            R[a,b,c,d] += Γ[d,b,a,c] + conj(Γ[c,a,b,d])
            for e = 1:sdim
                if b==d
                    R[a,b,c,d] -= Γ[a,e,e,c]
                end
                if a==c
                    R[a,b,c,d] -= conj(Γ[b,e,e,d])
                end
            end
        end
    end
    R
end

# I have put in an electric field in a silly way. Only use this for small intensity fields and slowly varying fields vis-a-vis bath
# At every point of time, one should ideally diagonalize H + V(t) and obtain R in this instantaneous eigenbasis. --- To be done later on.
struct Params
    H::AbstractMatrix{ComplexF64}
    R
    eigvals::AbstractVector{Float64}
    EF::Union{Nothing,Vector{Utilities.ExternalField}}
    EFops :: Vector{Matrix{ComplexF64}}
    secular::Bool
    secular_tol::Float64
end

function func_BRME(ρ, params, t)
    sdim = size(ρ, 1)
    H = deepcopy(params.H)
    if !isnothing(params.EF)
        for (ef, op) in zip(params.EF, params.EFops)
            H .+= ef.V(t) * op
        end
    end
    dρ = -1im * Utilities.nh_commutator(H, ρ)
    ω = params.eigvals .- params.eigvals'
    for a = 1:sdim
        for b = 1:sdim
            for c = 1:sdim
                for d = 1:sdim
			if params.secular
				if abs(ω[a,b] - ω[c,d]) <= params.secular_tol
                    			@inbounds dρ[a, b] += params.R[a, b, c, d] * ρ[c, d]
				end
			else
				@inbounds dρ[a, b] += params.R[a, b, c, d] * ρ[c, d]
			end
                end
            end
        end
    end
    return dρ
end

@doc raw"""
    get_Λs(ω::AbstractVector{Float64}, U::AbstractMatrix,
          Jw::AbstractVector{<:SpectralDensities.SpectralDensity},
          svec::AbstractVector{Matrix{ComplexF64}}, β::Real)
Return Λ matrices for system with eigenenergies `ω` and eigenstates `U`.

Λ is defined as
```math
\Lambda^{(n)}_{ab} = s^{(n)}_ab \tilde{C}_n(\omega_b - \omega_a)
```
where ``\tilde{C}_n(\omega)`` is the relevant correlation function of
the nth bath evaluated at inverse temperature `β`.
"""
function get_Λs(ω::AbstractVector{Float64}, U::AbstractMatrix,
               Jw::AbstractVector{<:SpectralDensities.SpectralDensity},
               svec::AbstractVector{Matrix{ComplexF64}}, β::Real)
    sdim = length(ω)
    Λ = Vector{Matrix{ComplexF64}}(undef, length(svec))
    for (n, (s, J)) in enumerate(zip(svec, Jw))
        s′ = U' * s * U
        Λ[n] = zeros(ComplexF64, sdim,sdim)
        for a = 1:sdim, b = 1:sdim
            Λ[n][a,b] = s′[a,b] * SpectralDensities.one_sided_spectrum(J, ω[b] - ω[a], β)
        end
    end
    Λ
end

function liouville_BRME(ρ0::AbstractMatrix{ComplexF64}, H::AbstractMatrix{Float64},
                        U::AbstractMatrix, Λs::Vector{Matrix{ComplexF64}},
                        svec::Vector{Matrix{ComplexF64}},
                        dt::Float64, ntimes::Integer)
    sdim = size(ρ0, 1)
    Id = I(sdim)
    ℒ = -im * (kron(H, Id) - kron(Id, transpose(H)))
    for (Λ,s) in zip(Λs, svec)
        s = U' * s * U
        ℒ -= kron(s * Λ, Id) - kron(Λ, transpose(s)) +
             kron(Id, transpose(Λ' * s')) - kron(s', transpose(Λ'))
    end
    expℒdt = exp(ℒ * dt)

    ρ = zeros(ComplexF64, ntimes+1,sdim,sdim)
    tmp = zeros(ComplexF64, sdim,sdim)
    ρ[1,:,:] .= U * ρ0 * U'
    ρᵥ0 = Utilities.density_matrix_to_vector(ρ0)
    ρᵥ1 = similar(ρᵥ0)
    for t in 1:ntimes
        mul!(ρᵥ1, expℒdt, ρᵥ0)
        transpose(@view ρ[t+1,:,:])[:] .= ρᵥ1[:]
        mul!(tmp, U, ρ[t+1,:,:])
        mul!(@view(ρ[t+1,:,:]), tmp, U')
        ρᵥ0 .= ρᵥ1
    end
    ρ
end

"""
    propagate(; Hamiltonian::AbstractMatrix{ComplexF64}, Jw::AbstractVector{T}, β::Real, ρ0::AbstractMatrix{ComplexF64}, dt::Real, ntimes::Int, sys_ops::Vector{Matrix{ComplexF64}}, secular::Bool, secular_tol::Float64, extraargs::Utilities.DiffEqArgs=Utilities.DiffEqArgs()) where {T<:SpectralDensities.AnalyticalSpectralDensity}
Given a system Hamiltonian, the spectral densities describing the solvent, `Jw`, and an inverse temperature, this uses Bloch-Redfield Master Equations to propagate the input initial reduced density matrix, ρ0, with a time-step of `dt` for `ntimes` time steps. The ith bath, described by `Jw[i]`, interacts with the system through the operator with the values of `svec[j]`. Wheter to use the secular approximation is specified by 'secular' with the corresponding tolerance 'secular_tol'. The default solver used here is Tsit5 with a relative and absolute error cutoffs of 1e-10.
"""
function propagate(; Hamiltonian::AbstractMatrix{ComplexF64}, Jw::AbstractVector{<:SpectralDensities.SpectralDensity}, β::Real, ρ0::AbstractMatrix{ComplexF64}, dt::Real, ntimes::Int, sys_ops::Vector{Matrix{ComplexF64}}, external_fields::Union{Nothing,Vector{Utilities.ExternalField}}=nothing, secular::Bool=false, secular_tol::Real=1e-10, extraargs::Utilities.DiffEqArgs=Utilities.DiffEqArgs())
    @assert secular_tol >= 0
    @assert ishermitian(Hamiltonian)
    for j in Jw
        @assert j isa SpectralDensities.AnalyticalSpectralDensity "Spectral density needs to be an AnalyticalSpectralDensity."
    end
    eigvals, eigvecs = eigen(Hamiltonian)
    eigvals = real.(eigvals)
    H_diag = diagm(eigvals)
    ρinit = eigvecs' * ρ0 * eigvecs
    if isnothing(external_fields) || !secular
        Λs = get_Λs(eigvals, eigvecs, Jw, sys_ops, β)
        0:dt:dt*ntimes, liouville_BRME(ρinit, H_diag, eigvecs, Λs, sys_ops, dt, ntimes)
    else
        R = get_Rtensor(eigvals, eigvecs, Jw, sys_ops, β)
        EFops = isnothing(external_fields) ? Matrix{ComplexF64}[] : [Matrix{ComplexF64}(eigvecs' * ef.coupling_op * eigvecs) for ef in external_fields]
        params = Params(H_diag, R, eigvals, external_fields, EFops, secular, Float64(secular_tol))
        tspan = (0.0, ntimes * dt)
        prob = ODEProblem(func_BRME, ρinit, tspan, params)
        sol = solve(prob, extraargs.solver, reltol=extraargs.reltol, abstol=extraargs.abstol, saveat=collect(0:ntimes) .* dt)
        sdim = size(ρ0, 1)
        ρs = zeros(ComplexF64, length(sol.t), sdim, sdim)
        for j = 1:length(sol.t)
            @inbounds ρs[j, :, :] .= eigvecs * sol.u[j] * eigvecs'
        end
        sol.t, ρs
    end
end

end
