# Scientific model and result-key reference

This quick reference maps the numerical code to exported quantities. For full derivations and examples consult [the manual](../README.md). [Scientific review](scientific_review.md) lists candidate changes, none enabled. Inputs and constants originate in the protected local reference. External optical constants were not re-evaluated.

## Event selection

For each acquisition, `Cuts` stores absolute seconds and reconstructed keV. Time and energy intervals are closed. Use the optional zero-quality flag if enabled. For all eligible events, the image maps each photon to one integer bin [y,x]. The six nonoverlapping rectangles use integer lower-inclusive and upper-exclusive bounds on both axes. `Selection.eligible` counts the camera population, `outside` counts eligible photons outside the union, and `counts` records six raw counts ordered by physical port. Internal `ports` is zero-based. All statistical outputs derive from these assignments.

## Out-only photon statistics

| Function | Input | Output or invariant |
|---|---|---|
| `AnalysisEngine.quantum_histograms` | Out Selection, minimum ns, maximum ms, widths K, phases F | `windows_s` and nested `histograms[j][k]`. K ∈ [2,100], F ∈ [1,16]. |
| `sparse_window_histogram` | Sorted relative seconds, D, width w, phase k/F | `counts[m]` = complete windows of multiplicity m, `total_bins`, `occupied`, `photons`, `duration_s`. |
| `loss_model` | E keV, beta, blade µm, CdTe mm, other transmission | `eta`, `blade_transmission`, `crystal_transmission`, `cdte_efficiency`, `bragg_deg` and supplied parameters. |
| `unfold_histogram` | Cₘ including zero, modeled η | `raw_single`, `raw_multi`, `single`, `multi`, `sigma`, `bounded` for one phase. |
| `corrected_quantum_result` | Histogram collection, model, fractional tolerance δ | Phase means, `measured_multi`, `multi_lower`, `multi_upper`, `upper95`, flagged phase counts and original histogram collection. |

At phase origin \(o=kw/F\), use \(M=\lfloor(D-o)/w\rfloor\) complete windows. The used interval is \([o,o+Mw)\). Run-length counting of integer IDs preserves coincidences across streaming chunks. \(C_0=M-\sum_{m>0}C_m\). Measured conditional multiples are \(\sum_{m>1}C_m/\max(1,\sum_{m>0}C_m)\). No dense empty-window vector or Poisson source fit is used.

The model uses wavelength 12.398419843320026/E Å, silicon spacing 5.431020511/√3 Å and Bragg angle arcsin(λ/2d). For β=1.58×10⁻⁹, E=26.5 keV and 150 µm equal blades, cube the single transmission exp(−4πβt/(λ cos θ)) in consistent units. Multiply by the CdTe interaction probability and other transmission. The inherited log-log interpolation between 20 and 26.7112 keV uses 21.44 and 9.834 cm²/g, density 5.85 g/cm³ and default thickness 1 mm.

For \(a=(\eta-1)/\eta,\ d_m=1-a^m,\ s_m=ma^{m-1}/\eta\), use \(d_1=s_1=1/\eta\). Over positive multiplicities let \(D_c=C\cdot d\). Raw estimates are \(C\cdot s/D_c\) and \(C\cdot(d-s)/D_c\). Single is clipped into [0,1] per phase before taking its complement. Raw and bounded values are averaged separately. The delta standard deviation uses \(\sqrt{C\cdot(s-p_1^\mathrm{raw}d)^2}/D_c\) with componentwise squares. RMS over offsets accounts for reused events without an independent-replicate gain.

The clipped 1.96σ multiple envelope takes extrema over nine sampled efficiencies in [η−δ,η+δ], deduplicated. Require η−δ > 0.5 and η+δ ≤ 1. A separate one-sided upper bound uses the maximum measured Wilson upper value over phases, or the zero-success formula \(1-0.05^{1/n}\) for n occupied windows. It uses 1 for zero occupied. Divide by (η−δ)² and cap at 1. The UI's green region is a reference plotting interpolation, not this bound.

## Two independent runs

`port_histograms` uses ceil(D/b) bins, nominal width b seconds, exact final edge D and a maximum of 100,000 bins per file. Integer indices are capped at the last bin. `out_edges` and `in_edges` are local to each run and the two `*_counts` arrays have six rows. The visual join adds `join_s` = selected Out duration to the second set of edges. No flux rescaling or temporal interpolation enters the plot.

`third_blade_model` uses E=26.5 keV, β=1.5829974×10⁻⁹, t=0.186 mm, angle 4.279° from the normal. It applies Beer–Lambert attenuation in cm along t/cos θ, rejecting optical depths above 700. `transmission` is T₃ and `absorption_fraction` is 1−T₃. These parameters are independent of occupancy.

`calculate_ifm_efficiency` takes two six-vectors and durations. Use α=In/Out duration, 1, or the supplied manual factor. For the chosen dark and companion ports define \(I=A_d-\alpha O_d\) and \(B=\alpha(O_d+O_p)-(A_d+A_p)\), where A means In and O means Out. `n_ifm` is I, `bomb_observed` is B, and `n_bomb` is B/T₃. `eta_raw` and `eta_corrected` are \(I/(I+B/T)\) for T=1 and T=T₃ respectively. A negative difference or nonpositive corrected denominator leaves both ratios undefined. Signed estimates remain.

For independent Poisson observations \(V_I=A_d+\alpha^2 O_d\), \(V_B=A_d+A_p+\alpha^2(O_d+O_p)\), and covariance −\(V_I\). `covariance_ifm_bomb_observed` records this covariance before transmission correction. The efficiency gradient with respect to counts is \(((1-\eta)\nabla I-(\eta/T)\nabla B)/(I+B/T)\). Sum squared components weighted by the corresponding counts and take the square root. The `*_sigma` fields are counting-only standard deviations, with fixed α and T₃. The displayed percentages multiply both estimate and uncertainty by 100.
