using Revise
using QuantumDynamics

H=[0 -181.5; -181.5 0] * 4.55633e-6 .+ 0.0im
β=1052.58

w, jw = SpectralDensities.tabulate(SpectralDensities.ExponentialCutoff(;ξ=0.121,ωc=900.065*4.55633e-6))
j = SpectralDensities.DiscreteOscillators(w,jw,false)
Jw= Vector{SpectralDensities.SpectralDensity}()
push!(Jw,j)

F0=Polaron.initial_variational_param_constructor(;Jw=Jw,bathwise_init_param=[1.0])

fH = Polaron.full_polaron_transform(; Hamiltonian=H, Jw=Jw, svec=[1.0 -1.0], β=β)
xfH, _ = Polaron.variational_hamiltonian(; Hamiltonian=H, Jw=Jw, svec=[1.0 -1.0], β=β, var_param=F0)
xλ = Polaron.variational_site_energy(; bath_indx=1, J=Jw[1], svec=[1.0 -1.0], F=F0[1])
λ = SpectralDensities.reorganization_energy(j)
l = Utilities.trapezoid(j.ω, (j.jw ./ j.ω .* (F0[1] .^ 2 .- 2 * F0[1])); discrete=true) / π

xH, F = Polaron.variational_polaron_transform(;Hamiltonian=H,Jw=Jw,β=β,init_var_param=F0,tolerance=1e-6)