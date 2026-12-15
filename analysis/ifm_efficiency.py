"""Two-port estimator and the independent third-blade-only transmission model."""

import math
import numpy as np

IFM_NORMALIZATIONS = {
    "Match selected durations": "duration",
    "Raw counts (equal exposures)": "raw",
    "Manual Object Out scale factor": "manual",
}


def third_blade_model(energy_keV=26.5, beta=1.5829974e-9, thickness_mm=0.186, angle_deg=4.279):
    """Beer-Lambert intensity transmission through ONLY the third Si blade.

    angle_deg is measured from the blade surface normal, so the path length
    is thickness / cos(angle). Beta is the supplied value at energy_keV.
    This is separate from the three-blade/detector quantum loss model.
    """
    values = (energy_keV, beta, thickness_mm, angle_deg)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Third-blade parameters must be finite.")
    if energy_keV <= 0 or beta < 0 or thickness_mm < 0 or not 0 <= angle_deg < 90:
        raise ValueError(
            "Use energy > 0, beta and thickness >= 0, and an angle from 0 to <90 degrees."
        )
    wavelength_cm = 12.398419843320026e-8 / energy_keV
    mu_cm_inv = 4 * math.pi * beta / wavelength_cm
    thickness_cm = thickness_mm / 10.0
    path_cm = thickness_cm / math.cos(math.radians(angle_deg))
    optical_depth = mu_cm_inv * path_cm
    if not math.isfinite(optical_depth) or optical_depth > 700:
        raise ValueError("Third-blade transmission is too close to zero for a stable correction.")
    transmission = math.exp(-optical_depth)
    return dict(
        energy_keV=energy_keV,
        beta=beta,
        thickness_mm=thickness_mm,
        angle_deg=angle_deg,
        wavelength_cm=wavelength_cm,
        mu_cm_inv=mu_cm_inv,
        thickness_cm=thickness_cm,
        path_cm=path_cm,
        optical_depth=optical_depth,
        transmission=transmission,
        absorption_fraction=-math.expm1(-optical_depth),
    )


def calculate_ifm_efficiency(
    out_counts,
    in_counts,
    out_duration_s,
    in_duration_s,
    model,
    ifm_port=2,
    paired_port=5,
    normalization="duration",
    manual_scale=1.0,
):
    """User's two-port count-difference method, with explicit exposure scaling.

    N_IFM = N_dark,in - alpha*N_dark,out
    B = alpha*(N_dark,out + N_pair,out) - (N_dark,in + N_pair,in)
    N_bomb = B/T3; eta = N_IFM/(N_IFM + N_bomb).
    Signed differences are retained. Nonphysical estimates are not clipped.
    """
    counts = []
    for label, values in (("Object Out", out_counts), ("Object In", in_counts)):
        arr = np.asarray(values)
        if arr.shape != (6,) or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{label} must contain six nonnegative integer port counts.")
        if (
            not np.all(np.isfinite(arr))
            or np.any(arr < 0)
            or np.any(arr != np.floor(arr))
            or np.any(arr >= 2**63)
        ):
            raise ValueError(f"{label} must contain six nonnegative integer port counts.")
        counts.append(arr.astype(np.int64, copy=True))
    out_counts, in_counts = counts
    if not all(math.isfinite(v) and v > 0 for v in (out_duration_s, in_duration_s)):
        raise ValueError("Both selected acquisition durations must be positive and finite.")
    if (
        ifm_port not in range(1, 7)
        or paired_port not in range(1, 7)
        or int(ifm_port) != ifm_port
        or int(paired_port) != paired_port
        or ifm_port == paired_port
    ):
        raise ValueError("Choose two different port numbers from 1 to 6.")
    ifm_port, paired_port = int(ifm_port), int(paired_port)
    if normalization == "duration":
        alpha = in_duration_s / out_duration_s
    elif normalization == "raw":
        alpha = 1.0
    elif normalization == "manual":
        if not math.isfinite(manual_scale) or manual_scale <= 0:
            raise ValueError("The manual Object Out scale factor must be positive and finite.")
        alpha = float(manual_scale)
    else:
        raise ValueError("Unknown exposure-normalization method.")
    transmission = model["transmission"]
    if not math.isfinite(alpha) or alpha <= 0 or not 0 < transmission <= 1:
        raise ValueError("Use a finite positive scale factor and transmission in (0, 1].")
    d, p = ifm_port - 1, paired_port - 1
    od, op, idark, ip = (
        float(out_counts[d]),
        float(out_counts[p]),
        float(in_counts[d]),
        float(in_counts[p]),
    )
    n_ifm = idark - alpha * od
    bomb_observed = alpha * (od + op) - (idark + ip)
    n_bomb = bomb_observed / transmission
    var_ifm = idark + alpha**2 * od
    var_bomb_observed = idark + ip + alpha**2 * (od + op)
    if not all(
        math.isfinite(v) for v in (n_ifm, bomb_observed, n_bomb, var_ifm, var_bomb_observed)
    ):
        raise ValueError("Counts or scale factors are too large for a finite efficiency estimate.")
    warnings = []
    if normalization == "raw" and not math.isclose(out_duration_s, in_duration_s, rel_tol=1e-6):
        warnings.append(
            "Raw-count mode uses alpha=1 despite unequal selected durations. "
            "The result requires equal incident fluence; select duration or manual normalization if needed."
        )
    reasons = []
    if n_ifm < 0:
        reasons.append("The inferred IFM excess is negative.")
    if bomb_observed < 0:
        reasons.append("The inferred bomb absorption is negative.")
    if n_ifm + n_bomb <= 0:
        reasons.append("The corrected efficiency denominator is not positive.")
    valid = not reasons
    warnings.extend(reasons)
    if not valid:
        warnings.append(
            "No physical efficiency is reported. Signed differences remain visible; "
            "check exposure scaling, counting statistics, port assignments, ROIs, and stability."
        )
    # I and B share the dark-port counts: Cov(I,B) = -Var(I).
    # Propagate from the FOUR independent observed Poisson counts instead
    # of treating the two derived differences as independent.
    observed = np.array([od, op, idark, ip])
    grad_i = np.array([-alpha, 0.0, 1.0, 0.0])
    grad_b = np.array([alpha, alpha, -1.0, -1.0])

    def estimate(t):
        denominator = n_ifm + bomb_observed / t
        efficiency = n_ifm / denominator
        gradient = ((1.0 - efficiency) * grad_i - (efficiency / t) * grad_b) / denominator
        sigma = math.sqrt(float(np.dot(gradient**2, observed)))
        return efficiency, sigma

    eta_raw, sigma_raw = estimate(1.0) if valid else (None, None)
    eta_corrected, sigma_corrected = estimate(transmission) if valid else (None, None)
    return dict(
        out_counts=out_counts,
        in_counts=in_counts,
        out_duration_s=out_duration_s,
        in_duration_s=in_duration_s,
        normalization=normalization,
        manual_scale=manual_scale,
        alpha=alpha,
        ifm_port=ifm_port,
        paired_port=paired_port,
        model=dict(model),
        n_ifm=n_ifm,
        bomb_observed=bomb_observed,
        n_bomb=n_bomb,
        n_ifm_sigma=math.sqrt(var_ifm),
        bomb_observed_sigma=math.sqrt(var_bomb_observed),
        n_bomb_sigma=math.sqrt(var_bomb_observed) / transmission,
        covariance_ifm_bomb_observed=-var_ifm,
        eta_raw=eta_raw,
        eta_raw_sigma=sigma_raw,
        eta_corrected=eta_corrected,
        eta_corrected_sigma=sigma_corrected,
        valid=valid,
        warnings=warnings,
    )
