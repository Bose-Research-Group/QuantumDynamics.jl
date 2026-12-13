"Collection of spectral densities commonly used to describe solvents."
module SpectralDensities

using DelimitedFiles
using LinearAlgebra
using ..Utilities

const references = """
- Makri, N. The Linear Response Approximation and Its Lowest Order Corrections: An Influence Functional Approach. The Journal of Physical Chemistry B 1999, 103 (15), 2823–2829. https://doi.org/10.1021/jp9847540.
- Bose, A. Zero-Cost Corrections to Influence Functional Coefficients from Bath Response Functions. The Journal of Chemical Physics 2022, 157 (5), 054107. https://doi.org/10.1063/5.0101396."""

"""
    SpectralDensity
Abstract base type for all spectral densities.
"""
abstract type SpectralDensity end

"""
    ContinuousSpectralDensity <: SpectralDensity
Abstract base type for all continuous spectral densities.
"""
abstract type ContinuousSpectralDensity <: SpectralDensity end
"""
    DiscreteOscillators <: SpectralDensity
Describes a bath of discrete oscillators. Contains:
- `ω`: frequencies of the different oscillators
- `jw`: spectral density for each of the oscillators
"""
struct DiscreteOscillators <: SpectralDensity
    ω::Vector{Float64}
    jw::Vector{Float64}
    classical::Bool
end
function read_discrete_jw(filename; skipstart=0, classical=false)
    w_jw = readdlm(filename; skipstart)
    DiscreteOscillators(w_jw[:, 1], w_jw[:, 2], classical)
end
function read_discrete_jw_over_w(filename; skipstart=0, classical=false)
    w_jw = readdlm(filename; skipstart)
    DiscreteOscillators(w_jw[:, 1], w_jw[:, 2] .* w_jw[:, 1], classical)
end
function read_huang_rhys(filename; skipstart=0, classical=false)
    w_S = readdlm(filename; skipstart)
    w_S[:, 2] .*= π .* (w_S[:, 1]) .^ 2
    DiscreteOscillators(w_S[:, 1], w_S[:, 2], classical)
end

"""
    tabulate(sd::DiscreteOscillators, full_real::Bool=true)
Returns `sd.ω` and `sd.jw`.
"""
function tabulate(sd::DiscreteOscillators, full_real::Bool=true)
    if full_real
        [-reverse(sd.ω); sd.ω], [-reverse(sd.jw); sd.jw]
    else
        sd.ω, sd.jw
    end
end

"""
    AnalyticalSpectralDensity <: ContinuousSpectralDensity
Abstract base type for all model analytical spectral densities. An analytical spectral density, `J`, can be evaluated at a frequency, `ω`, as `J(ω)`.
"""
abstract type AnalyticalSpectralDensity <: ContinuousSpectralDensity end
(sd::AnalyticalSpectralDensity)(ω::Number) = evaluate(sd, ω)
correlation_spectrum(sd::AnalyticalSpectralDensity, ω::Real, β::Real) = if abs(β*ω) < 1e-10
    correlation_spectrum_at_zero(sd, β)
else
    if sd.classical
        2.0 * sd(ω) / (β * ω)
    else
        2.0 * sd(ω) / (- expm1(-β * ω))
    end
end

"""
    one_sided_spectrum(sd, ω, β)
`Λ(ω) = ∫₀^∞ dt e^{iωt} C(t) = ½γ(ω) + iS(ω)`, with
`S(ω) = (1/2π) P∫ γ(ω')/(ω-ω') dω' = (1/2π) ∫₀^∞ dx [γ(ω-x) - γ(ω+x)]/x`.
"""
function one_sided_spectrum(sd::AnalyticalSpectralDensity, ω::Real, β::Real)
    s = 0.0
    h = characteristic_scale(sd) / 200
    for x in (h/2):h:sd.ωmax
        s += (correlation_spectrum(sd, ω - x, β) - correlation_spectrum(sd, ω + x, β)) / x
    end
    0.5 * correlation_spectrum(sd, ω, β) + 1im * s * h / (2π)
end

"""
    ExponentialCutoff <: AnalyticalSpectralDensity
Model spectral density with an exponential cutoff of the form:

``J(ω) = \\frac{2π}{Δs^2} ξ \\frac{ω^n}{ω_c^{n-1}} \\exp\\left(-\\frac{|ω|}{ωc}\\right)``

where `Δs` is the distance between the two system states, `ξ` is the dimensionless Kondo parameter, and `ωc` is the cutoff frequency. The model is Ohmic if `n = 1`, sub-Ohmic if `n < 1`, and super-Ohmic if `n > 1`.

The struct contains:
- `ξ`: Kondo parameter
- `ωc`: cutoff frequency
- `Δs`: the distance between the two states
- `n`: power of the polynomial
- `ωmax`: when discretized the points would lie in the symmetric interval, [-ωmax, ωmax]
- `npoints`: number of points of discretization
- `classical`: is the spectral density describing a classical bath?
"""
struct ExponentialCutoff <: AnalyticalSpectralDensity
    ξ::Float64
    ωc::Float64
    Δs::Float64
    n::Float64
    ωmax::Float64
    npoints::Int64
    classical::Bool
end
ExponentialCutoff(; ξ::Float64, ωc::Float64, n=1.0, Δs=2.0, ωmax=30 * ωc, classical=false, npoints=10000) = ExponentialCutoff(ξ, ωc, Δs, n, ωmax, npoints, classical)
evaluate(sd::ExponentialCutoff, ω::Number) = 2π / sd.Δs^2 * sd.ξ * sign(ω) * abs(ω)^sd.n * sd.ωc^(1 - sd.n) * exp(-abs(ω) / sd.ωc)
correlation_spectrum_at_zero(sd::ExponentialCutoff, β::Real) = if sd.n == 1
    4π / (sd.Δs^2 * β) * sd.ξ
elseif sd.n > 1
    0.0
else
    Inf
end

"""
    DrudeLorentz <: AnalyticalSpectralDensity
Model Drude-Lorentz spectral density of the form:

``J(ω) = \\frac{2λ}{Δs^2} \\frac{ω γ}{ω^2 + γ^2}``

where `Δs` is the distance between the two system states.

The struct contains:
- `γ`: cutoff frequency
- `λ`: reorganization energy
- `Δs`: the distance between the two states
- `ωmax`: when discretized the points would lie in the symmetric interval, [-ωmax, ωmax]
- `npoints`: number of points of discretization
- `classical`: is the spectral density describing a classical bath?
"""
struct DrudeLorentz <: AnalyticalSpectralDensity
    λ::Float64
    γ::Float64
    Δs::Float64
    ωmax::Float64
    npoints::Int64
    classical::Bool
end
DrudeLorentz(; λ::T, γ::T, Δs=2.0, ωmax=1000 * γ, classical=false, npoints=10000) where {T<:AbstractFloat} = DrudeLorentz(λ, γ, Δs, ωmax, npoints, classical)
evaluate(sd::DrudeLorentz, ω::Number) = 2 * sd.λ / sd.Δs^2 * ω * sd.γ / (ω^2 + sd.γ^2)
correlation_spectrum_at_zero(sd::DrudeLorentz, β::Real) = 4 * sd.λ / (sd.Δs^2 * sd.γ * β)
Δk_target(sd::SpectralDensities.DrudeLorentz, β::Real) = 2 * sd.λ / (sd.Δs^2 * sd.γ * β)

"""
    UnderdampedBrownian <: AnalyticalSpectralDensity
Model Underdamped Brownian spectral density of the form:

``J(ω) = \\frac{2λ}{Δs^2} \\frac{ω γ ω0^2}{(ω^2 - ω0^2)^2 + γ^2 ω^2}``

where `Δs` is the distance between the two system states.

The struct contains:
- `λ`: reorganization energy
- `ω0`: natural frequency
- `γ`: damping rate
- `Δs`: the distance between the two states
- `ωmax`: when discretized the points would lie in the symmetric interval, [-ωmax, ωmax]
- `npoints`: number of points of discretization
- `classical`: is the spectral density describing a classical bath?
"""
struct UnderdampedBrownian <: AnalyticalSpectralDensity
    λ::Float64
    ω0::Float64
    γ::Float64
    Δs::Float64
    ωmax::Float64
    npoints::Int64
    classical::Bool
end
UnderdampedBrownian(; λ::T, ω0::T, γ::T, Δs=2.0, ωmax=1000 * max(γ, ω0), classical=false, npoints=10000) where {T<:AbstractFloat} = UnderdampedBrownian(λ, ω0, γ, Δs, ωmax, npoints, classical)
evaluate(sd::UnderdampedBrownian, ω::Real) = 2 * sd.λ / sd.Δs^2 * sign(ω) * abs(ω) * sd.γ * sd.ω0^2 / ((ω^2 - sd.ω0^2)^2 + sd.γ^2 * ω^2)
correlation_spectrum_at_zero(sd::UnderdampedBrownian, β::Real) = 4 * sd.λ * sd.γ / (sd.Δs^2 * sd.ω0^2 * β)
Δk_target(sd::SpectralDensities.UnderdampedBrownian, β::Real) = 2 * sd.λ * sd.γ / (sd.Δs^2 * sd.ω0^2 * β)

characteristic_scale(sd::SpectralDensities.ExponentialCutoff)     = sd.ωc
characteristic_scale(sd::SpectralDensities.DrudeLorentz)          = sd.γ
characteristic_scale(sd::SpectralDensities.UnderdampedBrownian)   = max(sd.γ, sd.ω0)

"""
    tabulate(sd::AnalyticalSpectralDensity, full_real::Bool=true)
Returns a table with `ω` and `J(ω)` for ω between -ωmax to ωmax if `full_real` is true. Otherwise the table ranges for ω between 0 and ωmax with `sd.npoints`.
"""
function tabulate(sd::AnalyticalSpectralDensity, full_real::Bool=true)
    ωtmp = range(-sd.ωmax, sd.ωmax, length=2 * sd.npoints) |> collect
    ω = ωtmp[sd.npoints+1:end]
    if full_real
        jw = sd.(ω)
        vcat(-reverse(ω), ω), vcat(-reverse(jw), jw)
    else
        ω, sd.(ω)
    end
end

function tabulate_logspace(sd::T; lo_factor::Float64=1e-6) where T<:SpectralDensities.AnalyticalSpectralDensity
    ωc_scale = characteristic_scale(sd)
    ω = exp10.(range(log10(ωc_scale * lo_factor), log10(sd.ωmax), length=sd.npoints))
    ω, SpectralDensities.evaluate.(Ref(sd), ω)
end

"""
    SpectralDensityTable <: ContinuousSpectralDensity

Spectral density provided in tabular form. Contains a vector of `ω`s and a vector corresponding to `jw`s.
"""
struct SpectralDensityTable <: ContinuousSpectralDensity
    ω::Vector{Float64}
    jw::Vector{Float64}
    classical::Bool
end
function read_jw(filename; skipstart=0, classical=false)
    w_jw = readdlm(filename; skipstart)
    SpectralDensityTable(w_jw[:, 1], w_jw[:, 2], classical)
end
function read_jw_over_w(filename; skipstart=0, classical=false)
    w_jw = readdlm(filename; skipstart)
    SpectralDensityTable(w_jw[:, 1], w_jw[:, 2] .* w_jw[:, 1], classical)
end

"""
    tabulate(sd::SpectralDensityTable, full_real::Bool=true)
Returns `sd.ω` and `sd.jw`.
"""
function tabulate(sd::SpectralDensityTable, full_real::Bool=true)
    if full_real
        [-reverse(sd.ω); sd.ω], [-reverse(sd.jw); sd.jw]
    else
        sd.ω, sd.jw
    end
end

@doc raw"""
    reorganization_energy(sd::AnalyticalSpectralDensity)
Calculates the reorganization energy corresponding to any analytical spectral density.

``λ = \frac{Δs^2}{2π}\int_{-∞}^∞ \frac{J(ω)}{ω}\,dω``
"""
function reorganization_energy(sd::AnalyticalSpectralDensity)
    ω, jw = tabulate(sd)
    jw ./= ω
    Utilities.trapezoid(ω, jw) / 2π * sd.Δs^2
end

@doc raw"""
    reorganization_energy(sd::SpectralDensityTable)
Calculates the reorganization energy corresponding to any analytical spectral density.

``λ = \frac{1}{2π}\int_{-∞}^∞ \frac{J(ω)}{ω}\,dω``
"""
function reorganization_energy(sd::SpectralDensityTable)
    ω, jw = tabulate(sd)
    jw ./= ω
    Utilities.trapezoid(ω, jw) / 2π
end

@doc raw"""
    reorganization_energy(sd::DiscreteOscillators)
Calculates the reorganization energy corresponding to a bath of discrete oscillators.

``λ = \frac{1}{π}\sum_n \frac{j_n}{ω_n}``
"""
reorganization_energy(sd::DiscreteOscillators) = Utilities.trapezoid(sd.ω, sd.jw ./ sd.ω; discrete=true) / π

@doc raw"""
    mode_specific_reorganization_energy(sd::DiscreteOscillators)
Calculates the array of reorganization energies corresponding to each mode in a bath of discrete oscillators.

``λ_n = \frac{1}{π}\frac{j_n}{ω_n}``
"""
mode_specific_reorganization_energy(sd::DiscreteOscillators) = sd.jw ./ sd.ω ./ π

function polaron_shielding(sd::AnalyticalSpectralDensity, β::Real)
    ω, jw = tabulate(sd, false)
    jw ./= ω.^2 .* tanh.(ω * β / 2)
    Utilities.trapezoid(ω, jw) / π * sd.Δs^2
end
polaron_shielding(sd::DiscreteOscillators, β::Real) = Utilities.trapezoid(sd.ω, sd.jw ./ sd.ω.^2 .* coth.(sd.ω*β/2); discrete=true) / π

@doc raw"""
    discretize(sd::ContinuousSpectralDensity, num_osc::Int)
Discretizes a continuous spectral density into a set of `num_osc` oscillators by assigning equal portions of the total reorganization energy to each oscillator.
"""
function discretize(sd::ContinuousSpectralDensity, num_osc::Int)
    ωtmp, jw = deepcopy(tabulate(sd, false))
    dω = ωtmp[2] - ωtmp[1]
    jw ./= ωtmp
    Δs = (sd isa AnalyticalSpectralDensity) ? sd.Δs : 1
    ω = zeros(length(ωtmp) + 1)
    ω[2:end] .= ωtmp
    int_jw_over_w = cumsum(jw) * dω * Δs^2 / π
    integral_jw_over_w = zeros(length(ωtmp) + 1)
    integral_jw_over_w[2:end] .= int_jw_over_w
    per_mode_λ = integral_jw_over_w[end] / num_osc
    k = 1
    ωs = zeros(num_osc)
    for j in axes(integral_jw_over_w, 1)
        λj = (k - 0.5) * per_mode_λ
        if integral_jw_over_w[j] ≥ λj
            @assert integral_jw_over_w[j-1] < λj "The quadrature grid is too wide."
            # @assert integral_jw_over_w[j-1] < λj "The quadrature grid is too wide. $(integral_jw_over_w[j-1]), $(integral_jw_over_w[j]), $(λj)"
            ratio = (λj - integral_jw_over_w[j-1]) / (integral_jw_over_w[j] - integral_jw_over_w[j-1])
            ωs[k] = ratio * dω + ω[j-1]
            k += 1
        end
        if k>num_osc
            break
        end
    end

    cs = sqrt(2 * per_mode_λ) * ωs / Δs
    ωs, cs
end

end
