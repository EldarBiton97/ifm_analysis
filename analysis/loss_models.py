"""Three equal Si blades and CdTe interaction model for occupancy only."""

import math


def loss_model(energy_keV=26.5, beta=1.58e-9, blade_um=150.0, cdte_mm=1.0, other_transmission=1.0):
    """Return component transmissions and net Bernoulli detection probability."""
    # This two-point CdTe interpolation must not cross the 26.7112-keV Cd edge.
    if not (20.0 <= energy_keV <= 26.7112):
        raise ValueError(
            "This CdTe interpolation supports 20\u201326.7112 keV below the Cd K edge."
        )
    if min(beta, blade_um, cdte_mm) <= 0 or not (0 < other_transmission <= 1):
        raise ValueError("Use positive material parameters and other transmission in (0,1].")
    wavelength_A = 12.398419843320026 / energy_keV
    theta = math.asin(wavelength_A / (2 * (5.431020511 / math.sqrt(3))))
    silicon_mu = 4 * math.pi * beta / (wavelength_A * 1e-10)
    blade_transmission = math.exp(-silicon_mu * blade_um * 1e-6 / math.cos(theta))
    fraction = math.log(energy_keV / 20.0) / math.log(26.7112 / 20.0)
    mu_rho = math.exp(math.log(21.44) + fraction * (math.log(9.834) - math.log(21.44)))
    cdte_efficiency = -math.expm1(-mu_rho * 5.85 * cdte_mm / 10.0)
    eta = blade_transmission**3 * cdte_efficiency * other_transmission
    if not (0.5 < eta <= 1):
        raise ValueError(f"The modeled efficiency is {eta:.5g}; unfolding needs eta > 0.5.")
    return {
        "eta": eta,
        "blade_transmission": blade_transmission,
        "crystal_transmission": blade_transmission**3,
        "cdte_efficiency": cdte_efficiency,
        "other_transmission": other_transmission,
        "energy_keV": energy_keV,
        "beta": beta,
        "blade_um": blade_um,
        "cdte_mm": cdte_mm,
        "bragg_deg": math.degrees(theta),
    }
