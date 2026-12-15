"""Human-readable scientific reports from completed results."""


def ifm_efficiency_report(result):
    """A reproducible calculation record with the actual counts substituted."""
    r, m = result, result["model"]
    a, d, p = r["alpha"], r["ifm_port"], r["paired_port"]
    co, ci = r["out_counts"], r["in_counts"]
    od, op, idark, ip = int(co[d - 1]), int(co[p - 1]), int(ci[d - 1]), int(ci[p - 1])
    f = lambda v: f"{v:,.10g}"
    lines = [
        "INTERACTION-FREE MEASUREMENT EFFICIENCY",
        "Count-difference method; correction for the third Si blade only.",
        "",
        "1. COUNT THE RECONSTRUCTED PHOTONS",
        "One selected reconstructed photon inside a port ROI contributes one count.",
        "The table uses measured integer counts; it does not use absorption-corrected counts.",
    ]
    if "out" in r:
        for key, label in (("out", "Object Out"), ("in", "Object In")):
            selected = r[key]
            cuts = selected.cuts
            lines += [
                f"{label}: {selected.meta.path}",
                f"  Time: {cuts.start_s:.12g} to {cuts.end_s:.12g} s (inclusive endpoints).",
                f"  Duration: {cuts.end_s-cuts.start_s:.12g} s.",
                f"  Reconstructed energy: {cuts.energy_min:.12g} to {cuts.energy_max:.12g} keV (inclusive).",
                f"  Exclude calibration failures: {cuts.good_energy_only}.",
                f"  Selected outside the six ROIs: {selected.outside:,}.",
            ]
            if not cuts.energy_min <= m["energy_keV"] <= cuts.energy_max:
                lines.append(
                    "  NOTE: the supplied absorption-model energy is outside this selected energy interval."
                )
        lines += ["ROI bounds are [x_min,x_max) and [y_min,y_max); ports do not overlap."]
        if "rois" in r:
            for key in ("out", "in"):
                lines.append(
                    f"{key.capitalize()} ROI bounds: "
                    + "; ".join(f"P{i+1}={tuple(roi)}" for i, roi in enumerate(r["rois"][key]))
                )
        if any(bool(r[key].meta.attrs.get("synthetic_demo", False)) for key in ("out", "in")):
            lines += ["SYNTHETIC DEMONSTRATION DATA \u2014 not experimental results."]
    lines += ["", "Port       Object Out       Object In      Out / s       In / s"]
    for i in range(6):
        lines.append(
            f"{i+1:>4} {int(co[i]):>16,} {int(ci[i]):>15,} "
            f"{co[i]/r['out_duration_s']:>12.6g} {ci[i]/r['in_duration_s']:>12.6g}"
        )
    lines += [
        "",
        "2. PUT BOTH MEASUREMENTS ON THE SAME EXPOSURE BASIS",
        f"Selected durations: Out = {f(r['out_duration_s'])} s; In = {f(r['in_duration_s'])} s.",
        "alpha multiplies Object Out; Object In is the reference exposure.",
    ]
    if r["normalization"] == "duration":
        lines += [
            f"alpha = duration_in / duration_out = {f(r['in_duration_s'])} / "
            f"{f(r['out_duration_s'])} = {a:.12g}.",
            "This assumes the same incident photon rate in both selected intervals.",
        ]
    elif r["normalization"] == "raw":
        lines += ["Raw-count mode: alpha = 1. This assumes equal incident fluence."]
    else:
        lines += [
            f"Manual normalization: alpha = {a:.12g}.",
            "This is the total Out-to-In exposure/fluence factor. "
            "No additional duration factor is applied.",
        ]
    lines += [
        "Normalization changes only the efficiency calculation; the table retains the raw counts.",
        "",
        f"3. IFM EXCESS AT PORT {d}",
        f"N_IFM = N_{d}^in - alpha N_{d}^out",
        f"      = {idark:,} - ({a:.12g} x {od:,}) = {f(r['n_ifm'])}.",
        f"Approximate counting standard deviation: {f(r['n_ifm_sigma'])}.",
        "",
        f"4. MISSING PHOTONS IN THE PORT-{d}/PORT-{p} PAIR",
        f"B = alpha (N_{d}^out + N_{p}^out) - (N_{d}^in + N_{p}^in)",
        f"  = {a:.12g} x ({od:,} + {op:,}) - ({idark:,} + {ip:,})",
        f"  = {f(a*(od+op))} - {f(idark+ip)} = {f(r['bomb_observed'])}.",
        "B is the observed count deficit before the third-blade correction.",
        "",
        "5. EFFICIENCY BEFORE THE THIRD-BLADE CORRECTION",
        "eta_raw = N_IFM / (N_IFM + B)",
        f"        = {f(r['n_ifm'])} / ({f(r['n_ifm'])} + {f(r['bomb_observed'])}).",
        "",
        "6. TRANSMISSION THROUGH THE THIRD BLADE",
        f"E = {m['energy_keV']:.12g} keV; beta = {m['beta']:.12g}.",
        f"t3 = {m['thickness_mm']:.12g} mm = {m['thickness_cm']:.12g} cm.",
        f"theta = {m['angle_deg']:.12g} degrees from the blade surface normal.",
        "lambda = hc/E, with hc = 1.2398419843320026e-7 keV cm",
        f"       = 1.2398419843320026e-7 / {m['energy_keV']:.12g} = {m['wavelength_cm']:.12g} cm.",
        f"mu = 4 pi beta / lambda = {m['mu_cm_inv']:.12g} cm^-1.",
        f"Path length = t3 / cos(theta) = {m['path_cm']:.12g} cm.",
        f"Optical depth = mu t3 / cos(theta) = {m['optical_depth']:.12g}.",
        f"T3 = exp[-mu t3 / cos(theta)] = {m['transmission']:.12g} = {100*m['transmission']:.6f}%.",
        f"Third-blade absorption = 1 - T3 = {100*m['absorption_fraction']:.6f}%.",
        "The angle is converted to radians before evaluating cos.",
        "Beta is an editable supplied optical constant at the selected model energy; "
        "changing the energy does not automatically update beta.",
        "",
        "7. BOMB ABSORPTION BEFORE THE THIRD BLADE",
        "N_bomb = B / T3",
        f"       = {f(r['bomb_observed'])} / {m['transmission']:.12g} = {f(r['n_bomb'])}.",
        "Only this deficit is divided by T3; N_IFM is left unchanged, following the supplied method.",
        "",
        "8. THIRD-BLADE-CORRECTED IFM EFFICIENCY",
        "eta_IFM = N_IFM / (N_IFM + N_bomb)",
        f"        = {f(r['n_ifm'])} / ({f(r['n_ifm'])} + {f(r['n_bomb'])}).",
    ]
    if r["valid"]:
        lines += [
            f"Before blade correction: {100*r['eta_raw']:.6f}% "
            f"+/- {100*r['eta_raw_sigma']:.6f} percentage points (counting only, 1 sigma).",
            f"With third-blade correction: {100*r['eta_corrected']:.6f}% "
            f"+/- {100*r['eta_corrected_sigma']:.6f} percentage points (counting only, 1 sigma).",
        ]
    else:
        lines += [
            "Efficiency: not physically interpretable for these signed differences. No value is clipped."
        ]
    lines += [
        "",
        "9. COUNTING UNCERTAINTY",
        "Assume four independent Poisson counts: Out/IFM, Out/paired, In/IFM, In/paired.",
        "The exposure factor and third-blade transmission are treated as fixed.",
        "Var(I) = N_dark,in + alpha^2 N_dark,out.",
        "Var(B) = N_dark,in + N_pair,in + alpha^2 (N_dark,out + N_pair,out).",
        "Cov(I,B) = -Var(I), because I and B share the same dark-port counts.",
        "For eta = I / D, D = I + B/T:",
        "  d eta/dI = (B/T)/D^2; d eta/dB = -I/(T D^2).",
        "  Var(eta) = (d eta/dI)^2 Var(I) + (d eta/dB)^2 Var(B)",
        "             + 2 (d eta/dI)(d eta/dB) Cov(I,B).",
        "Use T=1 for the uncorrected value and T=T3 for the corrected value.",
        "The quoted uncertainty is an approximate standard deviation, not a confidence interval; "
        "near zero counts or physical boundaries it may be unreliable. "
        "It excludes uncertainty in beta, thickness, angle, flux normalization, and detector response.",
        "",
        "10. GEOMETRY AND MODEL ASSUMUMPTIONS",
        "The lead absorber lies between blades 2 and 3. Only third-blade loss changes "
        "which of the missing photons would instead be absorbed by the bomb.",
        "Blades 1 and 2 and the wedge are common upstream losses in both acquisitions. "
        "They are not included in this absorption correction.",
        "The three-blade/CdTe loss model on the Single-Photon Regime tab is not used here.",
        "This calculation assumes the paired-port deficit is attributable to the bomb, "
        "with stable alignment and collection acceptance after the chosen exposure normalization.",
        "Detector response is assumed common to both acquisitions and the paired ports. "
        "No separate detector correction or background subtraction is introduced.",
        "A single effective energy and Beer-Lambert transmission are used, matching the supplied method. "
        "The result is the inferred conditional IFM efficiency under these assumptions.",
    ]
    if r["warnings"]:
        lines += ["", "RESULT NOTES"] + r["warnings"]
    lines += [
        "",
        "Formula references (experimental inputs are supplied by the user):",
        "X-Ray Data Booklet, absorption length lambda/(4 pi beta): https://xdb.lbl.gov/xdb.pdf",
        "IFM figure of merit: https://physics.illinois.edu/people/Kwiat/interaction-free-measurements",
    ]
    return "\n".join(lines)


def quantum_report(result):
    selected = result["selection"]
    model = result["model"]
    rate = len(selected.times_s) / (selected.cuts.end_s - selected.cuts.start_s)
    first = result["histograms"][0][0]
    lines = [
        "OBJECT OUT \u2014 SIX-PORT UNION",
        f"Accepted photons: {len(selected.times_s):,}",
        f"Selected events outside ports: {selected.outside:,}",
        f"Detected rate: {rate:.6g} photons/s",
        f"Estimated incident rate: {rate/model['eta']:.6g} photons/s",
        "",
        "MODELED LOSSES",
        f"One Si blade: T = {model['blade_transmission']:.8f}",
        f"Three blades: T = {model['crystal_transmission']:.8f}",
        f"CdTe intrinsic efficiency: {model['cdte_efficiency']:.8f}",
        f"Other transmission / acceptance: {model['other_transmission']:.6g}",
        f"Total efficiency: {model['eta']:.8f}",
        f"Absolute efficiency tolerance: \u00b1{100*result['eta_tolerance']:g} points",
        "",
        f"AT {result['resolution_ns']:g} ns",
        f"P_incident(N=1 | occupied): {result['single'][0]:.10f}",
        f"P_incident(N\u22652 | occupied): {result['multi'][0]:.6e}",
        f"Approx. conditional 95% upper bound: {result['upper95'][0]:.6e}",
        f"Zero-offset occupied bins: {first['occupied']:,}",
        f"Zero-offset multiphoton bins: {int(first['counts'][2:].sum()):,}",
        f"Bounded finite-sample estimates: {int(result['bounded'].sum())}",
        "",
        "Only complete windows are included; offsets are averaged.",
        "Shading ends at the interpolated 0.99 crossing. It is not a confidence claim.",
        "Loss correction assumes independent detection with constant efficiency.",
        "The 3-blade model and event-selection acceptance are assumptions.",
        "Other transmission=1 omits wedge, air and selection losses.",
        "Charge-sharing may merge nearby photons; no merging/timing correction is added.",
        "95% bounds assume independent windows; offset copies do not add samples.",
        "Below the camera resolution, simultaneous occupancy is unresolved.",
    ]
    return "\n".join(lines)


def timeline_report(result, active_ports):
    out, inside = result["out"], result["in"]
    dout = out.cuts.end_s - out.cuts.start_s
    din = inside.cuts.end_s - inside.cuts.start_s
    lines = [
        f"Object Out: {out.cuts.start_s:g}\u2013{out.cuts.end_s:g} s",
        f"Object In: {inside.cuts.start_s:g}\u2013{inside.cuts.end_s:g} s",
        f"Insertion marker: {dout:g} s on joined display",
        f"Energy: {out.cuts.energy_min:g}\u2013{out.cuts.energy_max:g} keV",
        f"Displayed subplots: {', '.join(f'Port {p+1}' for p in active_ports) or 'None'}",
        "",
        "Port     Out counts       In counts   Shown",
        "",
    ]
    for port in range(6):
        flag = "yes" if port in active_ports else "no"
        lines.append(f" {port+1}   {out.counts[port]:12,d}   {inside.counts[port]:12,d}     {flag}")
    lines.extend(["", "Port     Out rate/s       In rate/s", ""])
    for port in range(6):
        lines.append(f" {port+1}   {out.counts[port]/dout:12.5g}   {inside.counts[port]/din:12.5g}")
    lines.extend(
        [
            "",
            f"Outside ROIs: Out {out.outside:,}; In {inside.outside:,}",
            "Counts are measured; no absorption correction or flux rescaling.",
        ]
    )
    partial = any(
        result[key + "_edges"][-1] - result[key + "_edges"][-2] < result["bin_s"] * (1 - 1e-9)
        for key in ("out", "in")
    )
    if partial:
        lines.append("Final partial bins have shorter exposure; widths are recorded in CSV.")
    return "\n".join(lines)
