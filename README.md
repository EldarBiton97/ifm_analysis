# IFM Analysis Studio

**Researcher's manual and numerical reference · version 2.0.0**

IFM Analysis Studio analyzes reconstructed photon-event files from two configurations of a six-output interferometer. It provides a detector view, a statistical estimate of single-photon operation, a time history for each port, and a two-port interaction-free measurement (IFM) efficiency calculation. Its default settings describe the supplied 26.5 keV triple-Laue silicon interferometer experiment. All results depend on the cuts, apertures, exposure assumptions and optical inputs you choose.

**Validation scope.** Every example and benchmark here is synthetic or analytic. The reference program is the local `ifm_parsed_analysis.py`, version 1.6.0-tk. No ESRF measurement has been opened, evaluated or used for validation. A successful demo establishes software behavior for the example format. Verify your file schema, exposure records, coordinates and results before drawing experimental conclusions.

## Contents

1. [Install, start and reproduce a demonstration](#1-install-start-and-reproduce-a-demonstration)
2. [Experiment, event format and analysis flow](#2-experiment-event-format-and-analysis-flow)
3. [Load measurements and set selections](#3-load-measurements-and-set-selections)
4. [Camera and port ROIs](#4-camera-and-port-rois)
5. [Single-photon regime](#5-single-photon-regime)
6. [Six port timelines](#6-six-port-timelines)
7. [Port counts and IFM efficiency](#7-port-counts-and-ifm-efficiency)
8. [Figures, typography and publication output](#8-figures-typography-and-publication-output)
9. [Numerical exports and reproducibility](#9-numerical-exports-and-reproducibility)
10. [First use with experimental files](#10-first-use-with-experimental-files)
11. [Performance and troubleshooting](#11-performance-and-troubleshooting)
12. [Python API, development and verification](#12-python-api-development-and-verification)

## 1. Install, start and reproduce a demonstration

### Local workstation

The PyCharm project module specifies `/mnt/data/eldar/conda_envs/ifm`. The shell may use a different interpreter. Check the executable before installing packages. From the existing project root on this machine you can run directly.

~~~bash
/mnt/data/eldar/conda_envs/ifm/bin/python main.py --demo
/mnt/data/eldar/conda_envs/ifm/bin/python main.py
~~~

In PyCharm select that project interpreter, set the working directory to the open `ifm_analysis` directory and run `main.py`. Put `--demo` in the script parameters for a populated example. The normal application starts with no data loaded. The window title is IFM Analysis Studio. This project does not require a directory rename.

### Environment and commands

The tested configuration is CPython 3.11.18, NumPy 2.4.6, h5py 3.16.0, Matplotlib 3.11.2 and PyQt6 6.12.1 on Ubuntu 26.04.1 LTS. Use the pins in `requirements.txt` to reproduce the tested direct dependencies in a suitable project environment. Other Python versions and platforms are unverified. The user interface needs a functioning Qt platform plugin and a desktop display. Automated Qt checks use the offscreen plugin.

~~~bash
python -c 'import sys; print(sys.executable, sys.version)'
python -m pip install -r requirements.txt
python -m pip check
python main.py
python main.py --help
~~~

The specified local interpreter already has the required packages. The installation step is for reproducing the setup. All subsequent commands assume `python` resolves to that environment. Use the absolute path above if needed. No GPU, JIT, Tk event loop or preprocessor installation is required.

| Command | What happens |
|---|---|
| `python main.py` | Opens the four-tab application with default scientific parameters. |
| `python main.py --demo` | Generates two temporary synthetic files and computes images, probabilities, timelines and IFM results in a background job. Closing the application removes these files. |
| `python main.py --write-demo synthetic-example` | Creates a **new** directory with two persistent HDF5 inputs and `SYNTHETIC_rois.json`. Choose an unused name. No GUI opens. |
| `python main.py --self-test` | Runs the ported original headless checks. Keep the tests package for this command. |
| `python -m unittest discover -v` | Runs the full suite including direct reference comparisons and offscreen widget interactions. Requires the protected reference for those comparisons. |

Use a single mode per launch. The demo indicator appears when any loaded input has the `synthetic_demo` attribute set. Keep both files synthetic when trying examples. Loading just one experimental file into the demo leaves a mixed pair and the old geometry. Start a new normal session for measurements. A missing synthetic flag is no guarantee of experimental origin.

### Guided first session

1. Launch the temporary demo. Wait for the synthetic completion message. In **Camera & Port ROIs**, inspect the dark spot at Port 2 in Object Out and the change in Object In. Hover or zoom to read detector coordinates. The simulation deliberately generates fewer Out photons at Port 2.
2. Select Port 2. The selected outline is heavier. Save the ROI definitions before experimenting with changes. Do not use these arbitrary rectangles as beam calibration.
3. Open **Single-Photon Regime**. Compare the shortest and longest rows of **Probability values**. At the shortest width no measured multiples appear in this simulation. The reported upper bound is still positive.
4. In **Measured multiplicity**, select the last width and offset 0/4. Compare the complete, occupied and multiphoton populations. Change the offset to inspect sensitivity to phase. These are different partitions of the same photons.
5. In **Six Port Timelines** select **Stack ports 2 and 5**. The two stairs on each axis come from different files. Toggle errors and inspect **Counts & rates**. Then restore all ports and Automatic layout.
6. Open **Port Counts & IFM Efficiency**. Read **Paper table**, then **Calculation details**. Compare the substituted values with the worked example in section 7. Save a CSV and inspect the adjacent settings and derivation.
7. Try changing the energy minimum to 24 keV. Old dependent figures and reports clear. Update the images, then calculate each desired analysis. Compare this behavior with a change to the title, which requires only a graphical redraw.

### Synthetic generator

`data_io.demo.write_demo_files` uses NumPy's default generator with seed 4711. It draws a Poisson number of events per port over eight seconds per file, uniform positions inside a four-pixel inset, uniform times, and normal energies with mean 26.5 and standard deviation 1.3 keV. A stable sort orders the merged stream. Coordinates and flags are uint16, energy float32 and time float64. All synthetic quality flags in this demo are zero. Datasets use LZF compression. The table gives simulation inputs, not observed count rates.

| Port | x bounds | y bounds | Out input rate /s | In input rate /s |
|---:|---|---|---:|---:|
| 1 | [35,85) | [45,100) | 120 | 118 |
| 2 | [115,165) | [45,100) | 3 | 48 |
| 3 | [195,245) | [45,100) | 140 | 134 |
| 4 | [275,325) | [145,200) | 110 | 62 |
| 5 | [355,405) | [145,200) | 100 | 30 |
| 6 | [435,485) | [145,200) | 150 | 75 |

Random totals fluctuate. After default selection the frozen demo contains 5,010 Out photons and 3,706 In photons. All selected photons happen to lie inside the demonstration apertures. The independent test fixtures add outside events, bad flags, malformed schemas, unequal intervals and boundary cases. The generator is a software exercise. It does not simulate interferometer physics, source bunch structure or detector electronics.

## 2. Experiment, event format and analysis flow

### Experimental interpretation

For the supplied experiment the interfering outputs are Ports 2 and 5. Port 2 operates near the dark fringe with the object absent. Inserting an opaque absorber between the second and third blades changes the interfering paths. The efficiency estimator uses the dark-port excess and the loss from the chosen **pair**. The other ports provide context through counts, rates and time histories. Their counts also contribute to the default six-port occupancy union. They do not enter the two-port differences unless you change the selected pair.

Keep three questions distinct.

* Where did selected photons arrive, and are the apertures appropriate? Use the camera.
* How often are multiple photons inferred within a chosen resolution window? Use the single-photon tab.
* How stable are the rates, and what efficiency follows from the two-port measurement under specified exposure and absorption assumptions? Use the timelines and the IFM tab.

A high single-occupancy probability alone does not measure IFM efficiency. Likewise a positive efficiency does not establish single-photon operation. The software applies no empirical background subtraction, phase fit, acquisition-gap correction or reference-port normalization.

~~~text
  Object Out HDF5                           Object In HDF5
         |                                         |
  independent time cuts + shared energy / optional quality
         |                                         |
  count image [y,x]                         count image [y,x]
         |                                         |
    Out six ROIs                               In six ROIs
         |                                         |
   time + port IDs ------------------------ time + port IDs
         |                 |                       |
         |          separate histograms            |
         |          joined for display             |
         |                                         |
   complete windows       six counts per run + selected durations
         |                                         |
   measured C_m                          excess I and deficit B
         |                                         |
   three blades + CdTe + acceptance       third blade only B / T3
         |                                         |
   incident P(1), P(≥2)                     inferred IFM efficiency
~~~

### Event contract

Each row represents one reconstructed photon. The analysis consumes only event coordinates, arrival time, energy and an optional quality flag. Extra datasets can coexist. No raw-hit decoding, clock reconstruction, charge-sharing calculation, localization, ToT calibration or electronics diagnostics occur here. A different detector must supply the same event conventions and compatible geometry. Its response may require new approved physical parameters or a revised model.

| HDF5 path | Meaning and validity |
|---|---|
| `/photons/x` | One-dimensional x pixel index, integer-valued 0–511. |
| `/photons/y` | One-dimensional y pixel index, integer-valued 0–255. |
| `/photons/toa_s` | Finite nondecreasing arrival time in seconds. Equal timestamps are permitted. |
| `/photons/energy_keV` | Reconstructed energy in keV. Nonfinite values fail energy selection. |
| `/photons/bad_energy_pixels` | Optional matching vector. With exclusion enabled only values equal to zero pass. |

The vectors have equal lengths and the file must have at least two rows before cuts. The root `format_version` defaults to `1.0` and its string representation must start with `1.`. An integer 1 alone lacks the dot. A `format_name` is carried as metadata if present. The reader requires no specific detector name. Root attributes are retained for numerical provenance. Scalar byte strings are decoded with UTF-8 replacement and ordinary NumPy values converted for JSON. Use JSON-compatible attributes for reliable export.

Root `export_time_start_s` and `export_time_end_s` define the acquisition interval. A missing endpoint falls back to the first or last photon respectively. Both must be finite, with end greater than start. A first or last photon outside the declared range by more than 10⁻⁸ s causes rejection. The fallback can hide real quiet time. Check it against an exposure log before interpreting rates. Optional `charge_sharing_window_ns` and `maximum_cluster_span_ns` are displayed as recorded processing metadata. Neither sets the integration width.

`data_io.hdf5_reader.read_metadata` checks at most 128 evenly distributed timestamps, including the endpoints. The streaming pass verifies sorted finite times inside each read and across adjacent chunks. A binary search depends on a sorted source, so this is not a certificate of sorting for arbitrary corrupt files. A malformed interval outside the read slice may evade detection. The source exporter should guarantee global order.

## 3. Load measurements and set selections

### Global controls

| Control | Initial value and allowed input | Effect |
|---|---|---|
| Load Object Out / Load Object In | No initial files. Choose HDF5 or use the all-files filter. | Opens an input read-only, reads metadata, sets this run's full time bounds and constructs its image under current energy and quality settings. |
| File field | Read-only name and total reconstructed count | Hover for the resolved path. Verify the configuration and avoid inadvertently choosing the same file twice. |
| Start / end (s) | 0 and 200 before load, then exported bounds. Each from −10⁹ to 10⁹ s. | Independent absolute cuts. End must exceed start. Edits invalidate analyses using that measurement. |
| Full interval | One button per file | Restores the corresponding metadata endpoints. |
| Energy min / max (keV) | 18 and 30, each −1000 to 1000 | Both runs use these limits. Maximum must exceed minimum. An edit invalidates selections and results. |
| Exclude flagged energies | On | Applies the optional zero-flag criterion to both inputs. Missing indicators are accepted. |
| Status, activity bar and Cancel | Idle initially | One expensive operation at a time. Progress text reports read percentages, widths or processing steps. Cancel requests interruption at the next check. |

Scientific number fields accept decimal or exponential notation, including `1e-3`. Use a decimal point. Invalid, infinite or out-of-range entries are rejected when the value is used. Hover over a numeric field to see bounds. Some parameters have additional cross-field constraints. A shared energy cut does not change either model's photon energy or beta.

### Exact population

For the chosen file, time bounds \(s,e\), energy limits \(E_l,E_h\), optional flag \(b\) and exclusion switch \(q\), an eligible event satisfies

\[
s\le t\le e,\quad E\text{ finite},\quad E_l\le E\le E_h,\quad
(\neg q)\lor(\text{quality absent})\lor(b=0).
\]

The reference time fields populate from metadata using 15 significant digits. Studio preserves this behavior. An amber border marks an endpoint whose metadata requires more digits. Hover to see the exact value. The initial image uses exact file bounds, so its export is disabled if those differ from the fields. A rounded lower bound can move upward or an upper bound downward, dropping boundary events on recalculation. Check the values against the file, type the exact endpoint if desired and update the image. A manually entered number is parsed directly. Full interval reinstates the reference formatting.

The interval validator allows metadata discrepancies of \(10^{-8}\max(1,|s_\mathrm{file}|,|e_\mathrm{file}|)\) seconds at the bounds. This does not expand the actual binary-search interval. The first index is the first timestamp at least s. The stop index is the first timestamp greater than e. Boundary ties are included. Two adjacent manually selected intervals can therefore reuse photons exactly on their shared endpoint.

Within this time slice, coordinates are validated before yielding the accepted rows. Out-of-range coordinates signal a file problem even if the row's energy would be rejected. The reference used range tests alone. Studio also rejects nonintegral and nonfinite coordinates and requires a vector for the optional flag. Valid coordinates retain their original meaning.

The camera counts every eligible event. Port selection further requires inclusion in one of the six nonoverlapping rectangles. **Eligible**, **inside** and **outside** obey eligible = inside + outside. The outside count is diagnostic. It is never added to a port or used as a background correction. The nominal exposure is \(e-s\) seconds, regardless of gaps.

### When to update

Changing a selection removes affected results. Press **Update camera images** to restore images or calculate directly in a scientific tab with valid apertures. Each action takes a snapshot of its inputs. File loading and calculations run off the GUI thread. The application can still accept edits, and a scientific edit while a job is outstanding can cause that result to be discarded. Wait for the status message before making successive changes to a long calculation.

A failed load leaves the previous committed dataset available. Read the file label after a failed attempt. The error dialog shows a short message with expandable details. Source identity uses resolved path, size and modification time in nanoseconds. A periodic check removes a changed or missing file. Reload after replacing a file. Close requests during jobs trigger cancellation and deferred shutdown.

## 4. Camera and port ROIs

### Detector images

This tab shows Object Out above Object In. It can display a single loaded run before the other is available. The horizontal axis is x in pixels and the vertical axis y in pixels, increasing upward from the lower left. Pixel centers are integers. The image extent is \([-0.5,511.5]\times[-0.5,255.5]\). An eligible event at (3,2) increments array entry `image[2,3]`. It contributes exactly one count regardless of energy or detector cluster size.

For each chunk, `analysis.photon_selection.count_image` encodes \(j=512y+x\), uses `numpy.bincount` with at least 131,072 entries, reshapes in row-major order to 256 × 512, and sums into int64. Thus

\[
H[y,x]=\sum_{i\ \mathrm{eligible}}\mathbf1(x_i=x,y_i=y),\qquad
\sum_{x,y}H[y,x]=N_\mathrm{eligible}.
\]

The two viridis colorbars show counts per pixel with independent normalization. A yellow pixel need not mean the same absolute count in both runs. Read the corresponding scale. **Logarithmic count scale** is initially on. Zeros are masked and each positive range runs from 1 to max(2, largest count). Turn it off for linear contrast. **Square pixels** is initially off, allowing the image to fit its axes. Turning it on fixes equal physical display units along x and y, giving a 2:1 full sensor. Either change redraws the saved image.

The sidebar summary shows selected versus total photons, exported and selected time ranges, two optional processing attributes and whether a quality column exists. These values help diagnose an empty image. Compare exposures and cuts before treating intensity differences as an effect of inserting the absorber.

### Six-rectangle editor

1. Choose the **active port** (initially Port 1). The active border is thicker. The six default outlines are blue, amber, green, violet-pink, vermilion and sky blue respectively. Numbers identify ports even when colors are difficult to distinguish.
2. The **Object Out / Object In** selector chooses which table you edit. **Share ROIs across measurements** starts on. A change to either run is copied to the other. Turning sharing off preserves two editable copies. Turning it back on copies the currently displayed table over both sets. Save independent layouts first if you may need them later.
3. Turn off toolbar pan and zoom. Left-drag a rectangle across either loaded image. Drawing selects that measurement in the table. For a drag from coordinates a to b, each lower edge is floor(min(a,b)+0.5) and upper edge ceil(max(a,b)+0.5), limited to the detector. A degenerate gesture is ignored. Positions in the table are integer pixel bounds.
4. For constant apertures, enable **Fixed drag W × H (px)**. The default size is 4 × 4. Allowed widths are integers 1–512 and heights 1–256. The lower-left snapped drag coordinate is the anchor even for a reversed drag. The upper edges are anchor plus size. A region extending off-sensor is rejected. Manual entries remain unrestricted by this convenience switch.
5. To set exact bounds, enter **x min, x max, y min, y max** for each of the six rows. An incomplete row is undefined. Invalid manual input clears that row's committed rectangle until corrected. A rejected graphical proposal leaves the previous valid rectangle intact. Watch the inline feedback.
6. **Clear port** removes the active port for the displayed set or both shared sets. **Save ROIs** and **Load ROIs** open JSON dialogs. Partial work can be saved. The statistical tabs require six complete regions for each run they use.
7. Recalculate affected results. Moving a rectangle changes port selection without rereading the image. **Update camera images** is needed when the underlying cut or source changes.

A port rectangle is the Cartesian product of two half-open intervals. For \((x_0,x_1,y_0,y_1)\) require \(0\le x_0<x_1\le512\) and \(0\le y_0<y_1\le256\). Included pixels satisfy \(x_0\le x<x_1\) and \(y_0\le y<y_1\). The number of pixels is \((x_1-x_0)(y_1-y_0)\). Adjacent edges are allowed. An overlap in both dimensions is rejected. One photon can increment at most one port.

**Synthetic geometry example.** A 4 × 4 aperture at x [10,14), y [20,24) includes x 10,11,12,13 and y 20,21,22,23. All 16 combinations are included. A photon at (14,21) is outside. Drawing the outline at (9.5,19.5) keeps its edges between pixel centers. A complete region containing zero photons is valid and yields zero counts.

### ROI files

The format marker, geometry, sharing switch and Out/In arrays reproduce the existing JSON structure. Entries are ordered Port 1 through Port 6. A null entry represents unfinished work. A shared file must specify matching sets. Here is a valid **synthetic partial** layout.

~~~json
{
  "format": "IFM port ROIs",
  "version": 1,
  "geometry": [512, 256],
  "shared": true,
  "rois": {
    "out": [[10,14,20,24], [14,18,20,24], null, null, null, null],
    "in":  [[10,14,20,24], [14,18,20,24], null, null, null, null]
  }
}
~~~

Apertures that clip a moving spot can change rates or simulate a deficit. A large region may add background. Independent regions can follow alignment shifts, but unequal collection areas can bias a comparison. Archive their exact coordinates. Confirm the physical numbering on your optical layout. Studio does not infer the port identities from brightness.

**Implementation and checks.** `core.models.validate_rois`, `data_io.roi_io`, `analysis.photon_selection`, `plotting.camera`, `ui.tabs.camera`. See `tests/test_reader.py`, `test_science.py`, `test_camera_gui.py` and `test_outputs.py` for corner pixels, boundary ties, 16-pixel area, geometry validation, real Qt drags, metadata, counts and figure output.

## 5. Single-photon regime

### What the four views answer

The input is **Object Out only**, following its selected time interval, shared energy and quality cuts, and the union of all six Out ROIs. Events outside the ports are excluded. A photon in Port 1 and a photon in Port 6 in the same window count as two photons in that window. Hiding ports on the timeline has no effect here.

| View | Question |
|---|---|
| Incident probabilities | Under the loss model, what fractions of incident occupied windows have one photon or several at each integration width? |
| Probability values | How do measured and inferred fractions compare, and what is the effect of bounding and uncertainty? |
| Measured multiplicity | What are the actual counts of windows containing m detections at one width and phase? |
| Loss model & details | What rate, transmission assumptions, shortest-window estimates, upper bound and warnings underlie this result? |

The calculation studies occupancy on the selected time scale. Timestamp digitization is the spacing of representable time values. Physical resolution is the ability of the measurement chain to distinguish photons, which may be coarser. Integration width is the chosen interval for counting detections. In this analysis the shortest width equals the entered assumed resolution. That setting does not infer the digitizer step, correct merging, measure timing response or resolve events on the physical transit time. The application never creates sub-resolution photons.

### Scientific controls

Press **Calculate corrected probabilities** after a scientific edit. The command requires at least two selected Out photons in the six-port union. Width and offset edits require rebinning. Loss edits reuse measured histograms while cached.

| Control | Default | Input range | Meaning |
|---|---:|---|---|
| Resolution (ns) | 1.5625 | 0.01–10⁶ | Assumed minimum width and dashed detector marker. |
| Largest (ms) | 1 | 10⁻⁶–10⁶ | Final width, strictly larger than the minimum and at most one tenth of the selected duration. |
| Widths | 24 | integer 2–100 | Geometric sampling including endpoints. |
| Offsets | 4 | integer 1–16 | Number of fractional-bin origins per width. |
| Energy (keV) | 26.5 | 20–26.7112 | Effective energy of the loss model, limited by the inherited CdTe interpolation. |
| Si β (×10⁻⁹) | 1.58 | 0.00001–1000 | Dimensionless imaginary refractive-index component after multiplying the entry by 10⁻⁹. |
| Each blade (µm) | 150 | 0.001–100000 | Normal thickness of each of three equal silicon blades. |
| CdTe (mm) | 1 | 0.001–100 | Thickness used for intrinsic interaction probability. |
| Other transmission | 1 | 0.0001–1 | Additional acceptance factor. At 1 there is no extra attenuation. |
| Tolerance (percentage points) | 0 | 0–49 | Absolute net-efficiency uncertainty scenario. An entry of 2 means ±0.02, without multiplying by η. |

The combined efficiency and the entire tolerance range must lie in \((0.5,1]\). Even inputs within the field ranges can violate this condition. Both optical models require you to supply the appropriate beta for the energy. They do not consult an optical database.

### Measured multiplicity and complete windows

Let \(D=e-s\) be the selected duration in seconds and \(u_i=t_i-s\) the sorted times relative to its start. Convert the inputs to seconds, \(w_0=10^{-9}r_\mathrm{ns}\), \(w_{K-1}=10^{-3}L_\mathrm{ms}\). The implementation calls `np.geomspace`. Mathematically for K points,

\[
w_j=w_0(w_{K-1}/w_0)^{j/(K-1)},\qquad j=0,\dots,K-1.
\]

For each width w and offset index \(k=0,\ldots,F-1\), use the origin \(o=(k/F)w\). The legal bin count is \(M=\lfloor(D-o)/w\rfloor\). Only times in \([o,o+Mw)\) are used. Assign each included event to \(\lfloor(u_i-o)/w\rfloor\), clipped to 0 through M−1 for numerical roundoff. Both leading and trailing incomplete regions are dropped. In particular an event exactly at the calculated upper edge is excluded here even though it passed the global cut. A timeline handles its final edge differently.

The event times are sorted, so equal bin indices occur in runs. Each run length is a multiplicity. The last run of each chunk is deferred until the next first index is known. If identical, add its count to the first run there. This also works when one bin spans several chunks. No array of length M is allocated. Empty bins are recovered by subtraction. Bin counts must fit a signed int64. The histogram array extends only to the largest observed multiplicity with at least slots 0 and 1.

Define \(C_m=\#\{\text{complete windows containing exactly }m\text{ detections}\}\). A bin with four detections contributes one to \(C_4\). The conservation checks are

\[
n_+=\sum_{m\ge1}C_m,\quad C_0=M-n_+,\quad
n_1=C_1,\quad n_{\ge2}=n_+-C_1,\quad N_\mathrm{used}=\sum_{m\ge1}mC_m.
\]

The **Measured multiplicity** selectors choose width in ns and offset as k/F. Switching either selector reads an existing histogram. The summary gives the complete, empty, occupied, single and multiple window counts and the number of included photons. Nonzero rows list m, \(C_m\), unconditional \(C_m/M\) and, for positive m, conditional \(C_m/n_+\). There is no conditional empty row. If \(n_+=0\), the occupied-conditioned distribution is undefined. The complete-window exposure at this phase is Mw seconds.

**Synthetic hand calculation.** Take D = 4 s, w = 1 s, zero offset and times 0.1, 0.2, 1.2, 2.2, 2.3, 2.4, 4.0 s. The last time lies at the excluded edge. The four multiplicities are 2,1,3,0. Thus \(C=[1,1,1,1]\), six photons are used and three windows are occupied. The unconditional multiple fraction is 2/4. Among occupied windows it is 2/3. This small direct kernel example uses a wider window than the GUI scan permits.

All windows are computed in floating-point seconds. A decimal boundary can lie on either side of a rounded quotient. Large time origins can lose precision upon subtraction. The algorithm matches the original rounding behavior and does not snap times to an assumed tick. Gaps inside a file remain part of D. Windows are not restarted independently within sub-acquisitions.

### Loss model and details

The detected rate in the report is the six-port accepted count divided by D, before dropping any incomplete windows. The estimated incident rate divides it by η. The interpretation requires the same constant detection probability for the entire selected population.

The supplied constants and units below specify the **retained model**. Write E in keV, wavelength in ångströms and blade thickness t in µm.

\[
\lambda_\text{Å}=12.398419843320026/E,\quad
d=5.431020511/\sqrt{3}\ \text{Å},\quad
\theta=\arcsin(\lambda_\text{Å}/(2d)).
\]

\[
\mu_\mathrm{Si}=\frac{4\pi\beta}{10^{-10}\lambda_\text{Å}}\ \mathrm{m}^{-1},
\qquad T_b=\exp(-\mu_\mathrm{Si}t\,10^{-6}/\cos\theta),\qquad T_\mathrm{crystal}=T_b^3.
\]

For CdTe, the two inherited mass attenuation points are 21.44 and 9.834 cm²/g at 20 and 26.7112 keV. The code interpolates in log energy and log coefficient. It does not extrapolate across the supplied edge.

\[
f=\frac{\ln(E/20)}{\ln(26.7112/20)},\qquad
\mu/\rho=\exp[\ln(21.44)+f(\ln(9.834)-\ln(21.44))].
\]

With thickness h in mm, assumed density 5.85 g/cm³ and additional acceptance A,

\[
\epsilon_\mathrm{CdTe}=1-\exp[-(\mu/\rho)\,5.85\,h/10],\qquad
\eta=T_b^3\epsilon_\mathrm{CdTe} A.
\]

The interaction term is evaluated using `-expm1`. The three equal blades are an explicit approximation. The CdTe factor represents an interaction under this model. It does not establish the efficiency of detecting full energy, reconstructing an event, surviving cuts or falling inside the ROIs. A can represent independently justified wedge, air or selection losses. Avoid double counting. The application does not infer A from the data.

**Default model calculation.** At the default inputs \(T_b=0.9381610394\), \(T_b^3=0.8257188137\), \(\epsilon_\mathrm{CdTe}=0.9971974566\), \(\eta=0.8234047009\). These are computed model values. They are independent of the third-blade-only correction in section 7.

### From detected to incident windows

Let P(z) be the generating function of incident photon number and Q(z) that of detections. Under independent Bernoulli detection of each photon with constant probability η, the conditional generating function for n incident photons is \((1-\eta+\eta z)^n\). Hence

\[
Q(z)=P(1-\eta+\eta z),\quad
P(z)=Q((z-1+\eta)/\eta).
\]

Set \(a=(\eta-1)/\eta\). Incident occupancy probability is \(1-P(0)=1-Q(a)\). The one-photon coefficient is \(P'(0)=Q'(a)/\eta\). Substituting the measured histogram, common normalization cancels. For positive m define

\[
d_m=1-a^m,\qquad s_m=m a^{m-1}/\eta,\qquad
D_c=\sum_{m\ge1}C_m d_m.
\]

\[
\widehat p_1^\mathrm{raw}=\frac{\sum C_m s_m}{D_c},\qquad
\widehat p_{\ge2}^\mathrm{raw}=\frac{\sum C_m(d_m-s_m)}{D_c}.
\]

Both are conditional on an **incident occupied** window. The implementation sets \(d_1=s_1=1/\eta\) exactly and evaluates the raw multiple numerator directly to avoid cancellation. The requirement η > 0.5 keeps \(|a|<1\). This inversion makes no Poisson-source assumption.

For each offset separately, bound the single estimate to [0,1] and define the displayed multiple as its complement. An offset is flagged if raw single lies below −10⁻¹² or above 1+10⁻¹². The clipping itself uses exact bounds. Average bounded values and raw values separately using `nanmean` across offsets. Offsets receive equal weight even if their occupied totals differ. The measured multiple column is the ordinary mean of \(n_{\ge2}/\max(1,n_+)\). A phase with no occupied windows therefore contributes zero to this measured column, NaN to unfolded values and a unit measured upper limit. Entirely empty groups can produce NaNs and warnings. Examine the individual histograms before interpreting them.

**Synthetic analytic inversion.** If incident probabilities for 0,1,2 photons are [0.7,0.2,0.1] and η=0.8, thinning produces [0.744,0.192,0.064]. For histogram [744,192,64], measured occupied single probability is 192/256 = 0.75. Inversion returns 0.2/0.3 = 2/3. The difference arises because even the occupancy condition changes under loss.

### Statistical uncertainty and upper limits

The approximate multinomial delta-method standard deviation per phase is

\[
\sigma=\frac{\sqrt{\max(0,\sum C_m(s_m-\widehat p_1^\mathrm{raw}d_m)^2)}}{D_c}.
\]

For the ratio of two weighted sums the derivative with respect to \(C_m\) is \((s_m-\widehat p_1^\mathrm{raw}d_m)/D_c\). The count-weighted sum of those derivatives vanishes. This removes the rank-one term of the multinomial covariance and yields the expression above. The complement has the same approximate standard deviation.

Let δ be the tolerance entry divided by 100. Use the unique values of nine evenly spaced efficiencies from η−δ to η+δ inclusive. At each efficiency, calculate the mean bounded multiple estimate v over offsets and \(s_\mathrm{RMS}=\sqrt{\operatorname{nanmean}_k(\sigma_k^2)}\). The lower band is the smallest \(\max(0,v-1.96s_\mathrm{RMS})\) over the grid. The upper band is the largest \(\min(1,v+1.96s_\mathrm{RMS})\). The offsets reuse photons, so their number never divides the variance as if they were independent acquisitions. With zero tolerance the grid reduces to a single efficiency. This is a statistical approximation combined with a parameter envelope. It gives neither simultaneous coverage over widths nor a calibrated distribution of optical uncertainty.

The separate one-sided upper limit uses the **measured** multiple fraction. With n occupied windows and x multiple windows, use 1 if n=0 and \(1-0.05^{1/n}\) if x=0 with n positive. Otherwise let \(p=x/n\), \(z=1.6448536269514722\) and use the one-sided Wilson expression capped at one,

\[
U=\min\left(1,\frac{p+z^2/(2n)+z\sqrt{p(1-p)/n+z^2/(4n^2)}}{1+z^2/n}\right).
\]

The reported corrected upper limit is \(\min(1,\max_k U_k/(\eta-\delta)^2)\). The maximum is across phases. Under thinning, the probability of detecting at least two given at least two incident photons is at least η². Conditioning measured fractions on detection instead of incident occupancy also changes their denominator. The retained conservative transformation uses that lower detection factor. It still assumes a suitable independent-window sampling model. A delta band can collapse at zero while this upper limit stays positive.

### Read the plot and values

The x-axis is integration time in ns, logarithmic by default and increasing to the right. The y-axis is dimensionless conditional probability. Default blue circles and line represent inferred one-photon occupancy. Vermilion circles and line represent inferred two-or-more occupancy. The lines connect computed points and do not fit a source model. A dashed vertical line at the assumed resolution indicates the lower modeled scale. Default y limits extend slightly outside [0,1] so boundary markers are visible.

* **Shade to interpolated P₁ = 0.99** starts on. Green extends from max(From, shortest width) to the reference automatic endpoint and vertically from zero to the single curve. **From** defaults to 1.5625 ns. **Legacy To** defaults to 100 ns. Both fields accept 10⁻⁶–10¹⁵ ns. The latter is exported but the baseline plotting function ignores it.
* The endpoint comes from `np.interp(0.99, single[::-1], widths_ns[::-1])`, capped at the last width. The fill height interpolates on log₁₀ width. If the high endpoint is no greater than the low endpoint there is no fill. Reversing the single array assumes monotone decrease, which is not guaranteed. A missing crossing can return an endpoint. Check the table. Shading is a visualization, not a confidence statement.
* **Statistical band / efficiency envelope** starts off. It shades the multiple curve's lower-to-upper envelope using its line color. It does not plot the distinct one-sided limit. Neither switch rebins data.
* **Probability values** lists width, measured multiple fraction, bounded incident single and multiple estimates, both raw estimates, envelope endpoints, corrected upper limit and number of bounded offsets. Display precision is limited for readability. Use CSV for full numerical output.
* **Loss model & details** includes selected and outside counts, detected and inferred rates, loss components and shortest-width conditional estimates. Its occupied and multiple counts refer to **zero offset**. The probabilities use all offsets. The bounded count in the report sums across widths and phases.

**Seeded synthetic example.** At 1.5625 ns the demo has bounded incident single 1 and multiple 0, but corrected upper limit about 0.0008816755. At 1 ms the measured conditional multiple fraction is 0.28224845 and inferred multiple is 0.33291479. The default envelope at 1 ms is approximately [0.31438410,0.35144547]. The upper limit there is 0.43941136. None is a beam measurement.

Short widths with few measured coincidences can be consistent with low multiphoton occupancy at that time scale. Check acceptance, timing and loss assumptions, the one-sided limit and sensitivity to phase. Trends at long windows can reflect simple accumulation. This analysis alone cannot establish a nonclassical source, separate unresolved arrivals, or bound photons at a shorter unobserved physical time.

**Implementation and checks.** `analysis.engine.AnalysisEngine.quantum_histograms`, `analysis.occupancy.sparse_window_histogram`, `analysis.loss_models.loss_model` and `analysis.unfolding` produce the values. `plotting.quantum` renders them and `data_export.reports.quantum_report` formats details. Tests in `test_original_checks.py` and `test_science.py` cover dense equivalence, chunk carry, boundary behavior, thinning inversion, limiting cases, phase reuse and uncertainty. `test_outputs.py` and `test_studio.py` exercise shading, controls and exports.

## 6. Six port timelines

### Joined display

Use these time series to inspect variations in flux, alignment or relative port populations before interpreting integrated counts. Both files, their own time cuts and all six regions per run are required. The shared energy and quality cuts apply. Only photons inside the selected port's rectangle contribute to its histogram. Nothing outside the rectangles is added. Subplot visibility never changes the underlying counts.

* **Bin width (s)** starts at 1. Accepted values are 10⁻⁹–10⁹ s with at most 100,000 bins in either run. Set a larger width if you exceed the cap. **Calculate six timelines** rebins the cached selections if available.
* **Show √N counting errors** starts off. When on, vertical error bars are centered at each bin midpoint with half-length \(\sqrt{N}\) counts for that bin. These are approximate Poisson counting errors. A zero-length bar for zero counts does not imply an exact zero rate. Negative ends can be hidden by the zero lower plot limit.
* Six port switches start on. **Show all** and **Omit all** change all six switches together. With none visible the plot gives an instruction. The full numerical output is still available.
* **Stack ports 2 and 5** selects just these ports with the second above the fifth in one column. **Show all** preserves the current arrangement, so choose Automatic again if you want two columns.
* **Arrange subplots** opens a dialog with visibility, row and column for all ports. **Automatic** assigns active ports in increasing port order with at most two columns. **Vertical** uses one column. **Custom** uses one-based positions 1–6 in each direction. Editing a position selects Custom. Use distinct cells even for hidden ports. Row 1 is top and column 1 left. Internal holes remain blank. Hidden cells beyond the last active row or column can disappear until re-enabled. **Apply** validates and redraws. **Close** leaves the last applied arrangement. To swap positions, edit both rows before Apply.
* **Export CSV + settings** writes all ports. Visibility, arrangement, error bars, labels, colors and sizing affect presentation only.

For a run of duration D with nominal bin width b, the bin count and local edges are

\[
J=\max(1,\lceil D/b\rceil),\quad e_j=jb\quad(0\le j<J),\quad e_J=D.
\]

For each selected event, compute \(j=\min(\operatorname{int}((t-s)/b),J-1)\). The quotient is nonnegative for selected times. Internal boundaries go to the following bin under exact arithmetic. The end timestamp belongs to the last bin. This endpoint rule conserves selected events. The code forms the integer \(pJ+j\) with zero-based port index p, accumulates the repeated IDs and reshapes to 6 × J. Counts from successive event blocks add as integers. Each port's bin sum equals its selected photon count.

Out edges start at zero. In edges are shifted by Out duration **only for display and the joined CSV fields**. The dashed vertical line represents the join at \(D_\mathrm{out}\). Out uses blue stairs with faint blue shading and In uses vermilion stairs with matching shading by default. The y-axis is measured photons per bin. The x-axis is joined display time in seconds. A real gap between files does not appear. There is no interpolation between files and no normalization by exposure, incident flux, detector transmission or bin width.

**Synthetic example.** For a six-second Out exposure and five-second In exposure with b=2 s, display edges are [0,2,4,6] and [6,8,10,11]. An Out photon exactly at the selected end enters the third Out bin. An In photon exactly at its start enters the first In bin. The final In bin lasts just one second. Lower counts there can result entirely from shorter exposure.

### Counts and rates

This view lists the absolute intervals, join, energy cut, visible ports and all measured counts with a shown flag. Rates are \(N_{p,r}/D_r\) photons per second for port p and run r. It lists outside-region counts and warns about partial bins when the final width is less than \(b(1-10^{-9})\). The warning tolerance only affects the text. Refer to CSV for exact widths.

Look for shared shifts across ports, sudden discontinuities inside a run, motion that clips an aperture, or rates inconsistent with the exposure assumption. A time series alone cannot distinguish motion from incident-flux change. Investigate against independent alignment and beam logs. Periods without acquisition may appear as empty bins.

**Implementation and checks.** `analysis.timelines.port_histograms`, `AnalysisEngine.timelines`, `plotting.timeline.normalize_visible_ports`, `timeline_layout`, `draw_timelines` and `ui.tabs.timeline.Arrange`. Tests in `test_science.py`, `test_original_checks.py`, `test_outputs.py` and `test_studio.py` verify counts, final bins, joined coordinates, all 64 visibility subsets at layout level, individual rendered ports and custom arrangements.

## 7. Port counts and IFM efficiency

### Paper table

Both selected files and complete ROI sets are required. Each cell contains the measured number of reconstructed photons in a port or its selected-duration rate. The six rows sum to the Total row. Events outside all regions are excluded. Bold teal identifies the active IFM pair. With the legend enabled the key also distinguishes these rows. The default column headings say **Bomb out** and **Bomb in**. Change them in Figure settings without changing file assignments.

The two large annotations give efficiency before and after the third-blade correction. Percentages are displayed with counting-only uncertainties in percentage points. The measured integer columns are unchanged by normalization or absorption correction. The IFM excess and corrected bomb absorption are displayed below. The caption records durations, scaling, pair, thickness, transmission, energy interval and the uncertainty convention. For nonphysical estimates the table retains counts and displays a warning in place of the efficiency.

### Inputs and exposure basis

| Control | Default | Allowed input and interpretation |
|---|---:|---|
| Dark | 2 | Integer 1–6. Port whose In excess defines I. |
| Companion | 5 | Integer 1–6 distinct from Dark. Other member of the interfering pair. |
| Exposure selector | Match selected durations | Choose duration matching, equal-exposure raw counts, or the manual total scale. |
| Manual Out factor | 1 | 10⁻¹²–10¹², enabled only in manual mode. |
| Energy (keV) | 26.5 | 0.001–10⁶, effective energy for third-blade absorption. |
| Si β (×10⁻⁹) | 1.5829974 | 0–10⁶ before multiplication by 10⁻⁹. Supply a consistent optical constant. |
| Thickness (mm) | 0.186 | 0–100, third blade only. |
| Angle from normal (°) | 4.279 | 0–89.999, incidence measured from the surface normal. |

These controls invalidate the IFM result. Press **Calculate counts and efficiency**. The engine reuses valid selected events. Editing the exposure mode or blade parameters does not invalidate detector images, occupancy or timelines.

Write Out counts as \(O_d,O_p\), In counts as \(A_d,A_p\) for the dark and paired ports. Let selected durations be \(D_o,D_i\). The factor α multiplies **Out**. In is the reference exposure.

| Mode | α | Assumption |
|---|---|---|
| Match selected durations | \(D_i/D_o\) | Same incident photon rate in both selected intervals. |
| Raw counts (equal exposures) | 1 | Equal total incident fluence. Unequal selected durations beyond the reference relative tolerance of 10⁻⁶ produce a warning. |
| Manual Object Out scale factor | entered factor | User supplies the entire Out-to-In fluence scale. There is no second duration multiplier. |

For example, if stable incident flux was measured for 200 s Out and 100 s In, duration scaling multiplies Out by 0.5. If an independent monitor has already determined the total fluence ratio, manual mode uses that number directly. There is no built-in reference-port fit. A scale estimated from photon counts is uncertain in reality. The baseline treats it as fixed.

### Calculation details

The read-only derivation contains paths, cuts, ROI tuples, outside counts, measured counts and rates. It then substitutes the chosen normalization, dark excess, paired deficit, uncorrected ratio, third-blade transmission, inferred bomb absorption and corrected ratio. It states the covariance calculation and model assumptions. Errors such as selecting identical ports prevent calculation. A model energy outside a run's selected energy range is noted in the report. **Export CSV + settings + calculation** writes the complete derivation alongside the table.

The IFM signal is the dark-port excess relative to the rescaled baseline. The observed missing paired photons are

\[
I=A_d-\alpha O_d,\qquad B=\alpha(O_d+O_p)-(A_d+A_p).
\]

Keep the signs. Dividing the deficit by third-blade transmission estimates how many photons were removed before that blade. The supplied physical model places the absorber between blades 2 and 3 and treats blades 1 and 2 and the wedge as common upstream losses. No three-blade or CdTe factor enters this calculation.

For E in keV, β dimensionless, t in mm and θ in degrees,

\[
\lambda_\mathrm{cm}=12.398419843320026\,10^{-8}/E,\quad
\mu_\mathrm{cm^{-1}}=4\pi\beta/\lambda_\mathrm{cm},\quad
\ell_\mathrm{cm}=\frac{t/10}{\cos(\theta\pi/180)}.
\]

\[
\tau=\mu\ell,\qquad T_3=e^{-\tau},\qquad
f_\mathrm{abs}=-\operatorname{expm1}(-\tau).
\]

Nonfinite optical depth or depth above 700 is rejected. Zero β or zero thickness gives unit transmission. With the default inputs, the modeled attenuation coefficient is about 4.25176841 cm⁻¹ and \(T_3=0.9237591067\). The equal-blade thickness used for occupancy is a different parameter.

\[
N_\mathrm{bomb}=B/T_3,\quad
\eta_\mathrm{raw}=\frac{I}{I+B},\quad
\eta_\mathrm{IFM}=\frac{I}{I+B/T_3}.
\]

Only B is divided by transmission. For nonnegative differences with positive denominator and \(0<T_3\le1\), the corrected efficiency cannot exceed the uncorrected efficiency. If I < 0, B < 0 or \(I+B/T_3\le0\), both ratios and their errors are withheld. JSON uses null and the text explains the failure. The signed intermediate values remain available. With I positive and B zero both ratios are 1. With I zero and B positive both are 0. The all-zero case is undefined.

### Counting uncertainty

Assume independent Poisson counts in the four measured cells. Treat α and T as fixed. The plug-in variances and covariance are

\[
V_I=A_d+\alpha^2 O_d,\quad V_B=A_d+A_p+\alpha^2(O_d+O_p),\quad
\operatorname{Cov}(I,B)=-V_I.
\]

The shared dark counts enter the two differences with opposite signs. For the inferred bomb count the variance is \(V_B/T_3^2\). For \(D_T=I+B/T\), first take \(T=1\), then \(T=T_3\). The ratio derivatives are

\[
g_I=(B/T)/D_T^2,\qquad g_B=-I/(T D_T^2).
\]

\[
\sigma_\eta=\sqrt{g_I^2V_I+g_B^2V_B+2g_Ig_B\operatorname{Cov}(I,B)}.
\]

The implementation evaluates the equivalent gradient directly against the four independent counts in order \((O_d,O_p,A_d,A_p)\). The gradients of I and B are \((-\alpha,0,1,0)\) and \((\alpha,\alpha,-1,-1)\). Squaring their combined coefficient per observed count and weighting by that count incorporates covariance. Omitting it would generally underestimate the variance for positive I and B.

These standard deviations exclude uncertain fluence, material parameters, alignment, detector response and model discrepancy. They are local approximations rather than exact confidence intervals, especially near zero counts or physical boundaries.

### Worked synthetic demonstration

Both demo durations are 8 s. With the default cuts and all six demonstration rectangles, observed **synthetic** counts are

| Port | Out | In | Out /s | In /s |
|---:|---:|---:|---:|---:|
| 1 | 928 | 930 | 116 | 116.25 |
| 2 | 25 | 395 | 3.125 | 49.375 |
| 3 | 1141 | 1052 | 142.625 | 131.5 |
| 4 | 882 | 476 | 110.25 | 59.5 |
| 5 | 839 | 224 | 104.875 | 28 |
| 6 | 1195 | 629 | 149.375 | 78.625 |
| Total | 5010 | 3706 | 626.25 | 463.25 |

With \(\alpha=8/8=1\), \(I=395-25=370\) and \(B=(25+839)-(395+224)=245\). The inferred bomb count is \(245/0.9237591067=265.22066\). Thus \(370/(370+245)=0.60162602\) before correction and \(370/(370+265.22066)=0.58247476\) after correction. \(V_I=420\), \(V_B=1483\) and the covariance is −420. The corrected counting standard deviation is approximately 0.04680578. The table rounds this example to **58.25 ± 4.68%**, meaning 4.68 percentage points.

Treat an unexpected negative signal as diagnostic. Check pair assignment, file order, independent ROI positions, normalization and drift. A positive result is physically interpretable only if the missing paired population is attributable to the absorber and the response and acceptance are sufficiently stable. The estimator by itself cannot verify those assumptions.

**Implementation and checks.** `analysis.ifm_efficiency.third_blade_model` and `calculate_ifm_efficiency` perform the calculations. `analysis.workflows.ifm` attaches the two selections. `plotting.ifm.draw_ifm_table`, `data_export.reports.ifm_efficiency_report` and `data_export.results.export_ifm_results` generate the outputs. `test_original_checks.py` includes an analytic T=0.8 case and 150,000 Poisson draws to check the propagated standard deviation. `test_science.py` verifies the covariance expression independently. `test_outputs.py` compares the IFM CSV and text bytes to the reference.

## 8. Figures, typography and publication output

### Move through a figure

Each analysis uses a Matplotlib QtAgg canvas in a scroll area. Drag the vertical splitter between controls and results to allocate space. The sidebar itself scrolls. The upper navigation row provides Home, Back, Forward, pan, rectangular zoom, the native subplot tool and save. Hover over tools for the backend's mouse instructions. The coordinate readout is useful for camera apertures and time positions. Turn off pan and zoom before drawing a camera rectangle. Use scrollbars to reach parts of a manually enlarged figure. Navigation changes the current view. A full re-render recreates axes, so set explicit limits in Figure settings to make ranges reproducible.

The second toolbar contains width and height in inches, **Resize**, **Fit to window**, the legend selector and **Figure settings**. If the toolbar is narrow, widen the pane or use its overflow control. **Export PDF / SVG / PNG** below the plot and the navigation save action share the validated exporter. An uncalculated or invalidated result cannot be exported through these controls.

### Fit and dimensions

Fit starts on. The nominal initial sizes are 11 × 7 inches except timelines at 11 × 9.5. Fit uses the available viewport subject to a readability minimum. At default fonts the logical minimum is 650 × 565 pixels for the camera, 650 × 550 for probabilities, 650 × 690 for timelines and 920 × 680 for the paper table. Larger font ratios raise these minima. A small window may therefore scroll even in fit mode.

Enter manual dimensions from 2 to 40 inches per side, then press Resize or Return. The scroll area retains the requested size, and the exporter uses the physical figure extent. Use **Fit to window** to resume responsive sizing. A manually sized 8 × 6 inch image at 300 dpi should be approximately 2400 × 1800 raster pixels. Very large settings can exceed the practical limits of your image viewer or available RAM.

**Figure settings → Dimensions** supports editing the full width and height or the nominal dimensions of each grid cell. Editing a size disables fit. The individual-cell checkbox determines which pair is authoritative. Displayed dimension entries accept 0.001–100 inches during editing, but the resulting manual figure must fit the 2–40 inch range. For C columns, R rows, fractional boundaries l,r,b,t and spacing \(w_s,h_s\), the size of one nominal cell in a W × H inch figure is

\[
W_c=W(r-l)/[C+(C-1)w_s],\qquad
H_c=H(t-b)/[R+(R-1)h_s].
\]

The editor inverts these expressions when you enter a cell size. Cells share one nominal size. Locked aspect, colorbar insets, deleted grid cells and table bounding boxes can change the actual artist area. The camera grid is two rows and one column. Probability and table each use a single cell. Timeline grid extents come from the active arrangement.

The same page provides **left, bottom, right, top** in [0,1] and **wspace, hspace** in [0,2]. Right minus left and top minus bottom must exceed 0.02. Horizontal and vertical spacing are relative to the average cell width and height. **Reset margins and dragged legend** restores default margins and clears a dragged legend when applied. The native Qt subplot configuration tool also adjusts the Matplotlib margins interactively. Its changes are tracked for redraw and export. If you need precise cell sizes use Dimensions after selecting the layout.

| View | Left | Bottom | Right | Top | wspace | hspace |
|---|---:|---:|---:|---:|---:|---:|
| Detector images | .08 | .15 | .88 | .88 | .20 | .30 |
| Incident probabilities | .10 | .16 | .96 | .87 | .20 | .25 |
| Joined display | .08 | .15 | .97 | .88 | .18 | .34 |
| Paper table | .03 | .08 | .97 | .90 | .20 | .20 |

### Labels and fonts

**Figure settings → Labels & fonts** has a multiline title. Use Enter for title breaks. Use the literal sequence `\n` inside single-line axis, colorbar and subtitle fields. Empty text hides that label. Matplotlib mathtext between dollar signs is supported. Verify appearance in the final output file. The headline and footer wrap according to physical width.

| Plot | Initial heading and labels |
|---|---|
| Camera | Reconstructed Photon Positions. x (pixel), y (pixel), Photon counts. Object Out and Object In subtitles. |
| Probability | Estimated Single-Photon Regime / Corrected for Crystal and Detector Losses. Integration time (ns), estimated conditional probability. |
| Timeline | Port-Resolved Photon Counts Before and After Object Insertion. Joined display time (s), Photon counts / bin. Port 1 through Port 6 subplot labels. |
| Table | Port-resolved photon counts. Bomb out and Bomb in column groups, six editable port row labels. |

Camera subtitles are editable independently. The time and energy append switches, both on by default, apply to nonempty subtitles. Turn both off for literal labels only. Blank a subtitle to hide it including all appended detail. The square-pixel checkbox mirrors the sidebar. Timeline titles and table row labels follow port identity even when displayed positions change.

Font sizes are in points, each from 5 to 48. Defaults are **Headline 14**, **Axes / subplots 11**, **Ticks 9**, **Legend 9.5**, **Caption / notes 9.5**. Axis sizing also controls numeric table cells and header labels. Caption size affects camera region numbers and IFM annotations. The table uses headline sizing for valid efficiency values. Allow additional room for large labels. Automatic fitting does not guarantee that arbitrary text, external legends and manual margins will fit together.

### Legends

Initial placement is hidden for camera and paper table and best for probabilities and timelines. Choices include best, outside top/right/bottom, upper or lower right/left, upper or lower center, center left/right, center and hide. The camera key identifies defined ports, or all six before definition. The timeline legend belongs to the first active port axis. External placement uses axes-relative anchors, so decrease right/top or increase bottom margins if the exported legend would extend beyond the canvas.

Drag a visible legend with the mouse. Release records its position in axes coordinates. A new toolbar location clears that position. In the dialog check **Reset dragged legend** to discard a custom placement while retaining the named location. Hide disables the legend artist. The stored setting and optional custom coordinates travel with figure presets and numerical settings.

### Axes and curves

**Axes** is available for the three plotted analyses. Blank minimum and maximum fields retain the default limits. Enter x and y limits independently, with minimum smaller than maximum. The same explicit ranges apply to each relevant subplot. Camera coordinates retain linear spacing. In the other plots choose linear or log separately for x and y. The standard probability x-axis is logarithmic. Timeline axes and probability y are initially linear. All explicit log limits must be positive. Zero counts, zero probabilities, negative error ends and time zero cannot appear on a logarithmic scale. Inspect the linear plot before interpreting a missing feature.

**Curves** is available for the probability and timeline plots. Each of the two series has an independent line color, width from 0–12 points and solid, dashed, dash-dot or dotted style (`-`, `--`, `-.` or `:`). Use a Matplotlib color string, a hex value or **Choose** for a color dialog. Default colors are blue `#0072B2` for single or Out and vermilion `#D55E00` for multiple or In. Default line widths are 2 points for probabilities and 1.2 points for timelines. Timeline shading and error bars follow the corresponding series color.

For probability points choose circle, star, triangle up, triangle down, square, diamond, pentagon, hexagon, plus, cross or none. Marker size is 0–25 points, initially 3.5 with a circle and the curve's original color. Marker color is independent. Zero marker size suppresses points. Zero curve width allows points alone. **Reset curve and point styles** restores these defaults without replacing unrelated edits. The dashed reference markers remain fixed explanatory artists.

### Apply, presets and printing

* **Apply** validates and redraws from completed results. **Close** dismisses the dialog. Changes already applied persist. Unapplied controls do not change numerical results.
* **Restore defaults** rebuilds the editor with the current plot type's defaults and fit enabled. Apply to commit. A reset also restores timeline visibility/layout or camera aspect where applicable.
* **Save preset** writes the editor's figure style to JSON. **Load preset** accepts a matching plot preset or the `figure_settings` section of a numerical settings JSON. Press Apply after loading. Styles include labels, colors, fonts, axes, legend, arrangement where applicable and sizing mode. They exclude source data, cuts, science parameters and sidebar-only switches such as error bars, camera log and the uncertainty band. A fit preset adapts to the receiving viewport. Use manual dimensions for a fixed publication footprint.
* Choose PDF or SVG to retain vector lines and text where supported. Camera intensities remain raster image data inside vector containers. PNG is rendered at 300 dpi. Figures have a white background and preserve the canvas extent. They are not tightly cropped. Preview legends, titles, table totals and captions in the actual exported file.
* Figure export temporarily blocks draw callbacks to avoid invoking the camera selector on a vector backend. Export runs on the GUI thread for canvas consistency. Large raster images or hundreds of thousands of error bars can take time. Export the numerical CSV separately.

Figure changes do not call the analysis engine. Implementation lives in `plotting/styles.py`, `plotting/common.py`, the individual renderers, `ui/figure_settings.py` and `ui/plot_panel.py`. See `test_panel.py`, `test_original_checks.py`, `test_outputs.py` and `test_studio.py` for scrolling, margins, presets, navigation, label sizing and export checks.

## 9. Numerical exports and reproducibility

### File sets

Use the sidebar export button after calculation. A CSV path produces a companion file by **appending** `.settings.json`. The IFM action additionally appends `.calculation.txt`. For example `run7.csv` produces `run7.csv.settings.json` and `run7.csv.calculation.txt`. The worker prepares the bundle in the target directory, checks sources, then replaces the output files individually. Use unique names. A later export with the same base name can replace companions. Keep input files separate from outputs. Replacement of multiple files is not a filesystem-wide transaction.

CSV files use a header row, comma separation and UTF-8. Use a reader that preserves full floating-point precision. Interactive displays round numbers. Every numerical settings file records application identity, version, analysis, resolved input paths, root metadata, cuts, regions and figure settings. For quantum exports the ROI field is the Out list. Timeline and IFM exports store a dictionary of both lists. Numerical exports and reports may contain absolute paths and metadata. Review these before sharing.

### Probability CSV

Default `ifm_single_photon.csv` contains one row per sampled width, in increasing order.

| Column | Meaning |
|---|---|
| `integration_time_ns` | Width in ns, converted from the internal seconds vector. |
| `p_incident_n1_given_occupied` | Phase mean of bounded single probabilities. |
| `p_incident_nge2_given_occupied` | Phase mean of bounded multiple probabilities. |
| `raw_p_n1`, `raw_p_nge2` | Phase means before bounding. |
| `approx_multi_lower`, `approx_multi_upper` | Combined approximate band and tolerance envelope for multiples. |
| `conditional_multi_upper95` | One-sided corrected upper bound, conservative across offsets. |
| `measured_multi_given_occupied` | Mean conditional detected multiple fraction. |
| `bounded_offsets` | Number of offsets flagged by the finite-sample threshold. |

The JSON includes model inputs and outputs, tolerance in absolute probability, offset count, resolution, conditioning, loss method, complete-window flag and legacy shading endpoints. Studio adds the exact vector of widths in seconds and display details. The CSV aggregates phases. Retrieve per-phase `histograms` through the Python API for a full multiplicity audit.

### Timeline CSV

Default `ifm_port_counts.csv` contains one row per measurement, port and bin. Out precedes In, each ordered by port number then time. `measurement` and `port` identify the population. `original_start_s` and `original_end_s` use absolute file coordinates. `joined_start_s` and `joined_end_s` are the display edges. `bin_width_s` is the actual exposure span of that bin. `counts` is the integer count and `poisson_sigma` its square root, even with error bars hidden. Divide counts by actual widths only in a separately documented rate analysis. The plotted heights are counts.

The JSON records nominal width, join, one-based visible ports, display order and absence of flux rescaling. All six numerical series are exported even if every subplot is hidden.

### IFM CSV and derivation

Default `ifm_efficiency_counts.csv` has six rows, excluding the displayed total. `port` and `role` identify the pair (IFM or paired) and leave other roles blank. `object_out_counts` and `object_in_counts` are raw integers. `object_out_duration_s` and `object_in_duration_s` are selected spans. `object_out_rate_per_s` and `object_in_rate_per_s` are the measured rates. `out_scale_factor` is α, `scaled_object_out_counts` is α times the Out count and `in_minus_scaled_out` is the signed difference. The dark row gives I directly.

The JSON includes both arrays, duration and normalization choices, model parameters, α, I, B, corrected bomb absorption, their counting errors, observed covariance, both efficiencies and errors, validity, warnings and outside counts. The text is the **Calculation details** derivation including assumptions. Keep the CSV, JSON and text together. `data_export/results.py` and `data_export/reports.py` implement these formats.

### Minimum reproducibility record

1. Retain unmodified source files, independent checksums, beamline acquisition logs and preprocessing version outside the analysis results. The application uses size/mtime to check changed files. It does not hash every acquisition.
2. Record file roles, exported and selected intervals, any missing exposure metadata, energy range, quality column presence and cut flag.
3. Save the ROI JSON with geometry and sharing convention. Verify complete definitions and document any difference in acceptance.
4. Save each numerical bundle with a unique analysis identifier. Retain all model parameters, timing interpretation, external flux factors and how they were obtained.
5. Save the current figure preset and final vector or raster figure. Record any transient toolbar zoom separately or set explicit axis limits. A figure alone cannot reconstruct selections or uncertainty assumptions.
6. Retain the environment versions and the exact program release. There is no session reloader. To reproduce a run, load the source files and ROI JSON, restore selections and parameters from the sidecars, calculate and optionally import their figure settings.

## 10. First use with experimental files

1. Run the tests and reproduce the synthetic counts first. Start a fresh normal window.
2. Load the **object-absent** file as Out and the **absorber-inserted** file as In. Check total events, paths, units, acquisition start/end and processing metadata. Confirm that source timestamps are already globally sorted. Check that both inputs describe the intended conditions.
3. Compare full intervals to externally known exposures. Find acquisition breaks, flux transients or missing endpoints before relying on duration normalization. Select independent valid intervals and shared limits. Verify the optional flag semantics with the exporter.
4. Compare the two camera images with known detector landmarks. Verify x, y, orientation, pixel centers and port numbering. Test a small aperture against an independent count. Save the production geometry separately from the demo.
5. Calculate timelines. Sum exported counts by port and measurement and compare against the paper table. Confirm that counts outside the ROIs plus the six counts agree with each camera selection. Account for short last bins.
6. Assess port stability and normalization with independent monitors. Enter the correct dark and paired ports. Confirm the third-blade optical data with the experiment log. Read every substituted step and investigate warnings.
7. For occupancy, establish the effective timing resolution and acceptance independently. Check whether a continuous-span calculation is appropriate. Inspect phase variation, raw estimates, bounded offsets, measured multiples and upper limits. Justify any nonzero tolerance.
8. Cross-check representative outputs using the protected reference numerical functions on the same inputs and compare CSVs. The original GUI has a Tk alias issue described in the audit. Retain any mismatch, exact settings and a minimal reproducible case for review.

No step here reconstructs photons or modifies the measured HDF5 inputs. Compatibility and scientific adequacy on these measurements remain to be verified by the experimenter.

## 11. Performance and troubleshooting

### Costs and cache behavior

Read requests are bounded to 1,000,000 rows. Binary search reduces the time slice. The camera and ROI selection have different cached products and may each require their own pass. The selected stream stores float64 seconds and int8 port identities, approximately nine bytes per selected photon before array overhead. Concatenation, masks, decoded HDF5 buffers, index arithmetic and plotting require extra memory. Six-port counts and images use integer precision. The occupancy algorithm never creates a vector of every possible empty nanosecond bin. It still stores a multiplicity histogram up to the largest observed m for every phase and width.

| Edit | Invalidated product | What can be reused |
|---|---|---|
| Out file or time | Out image, occupancy, timelines, IFM | In products if still cached |
| In file or time | In image, timelines, IFM | Out occupancy and Out image |
| Shared energy or quality | Both images and all scientific results | Prior exact-key entries until eviction |
| ROI | Relevant assigned stream and dependent results | Detector images |
| Width scan or offsets | Measured and inferred occupancy results | Assigned Out photons |
| Occupancy loss or tolerance | Inferred results | Measured histograms with matching inputs |
| Timeline width | Timelines | Both selections and IFM |
| IFM pair, normalization or blade | IFM result | Both selections, timelines and occupancy |
| Figure label, styling, visibility, band | Presentation only | All valid numerical results |

The engine retains at most four images, two selections, two measured scans and two joins. Selection hits refresh order. Derived products can keep references to arrays evicted from the direct selection cache. These limits bound entry count, not total bytes. A nonzero selected start can require another relative time array. For very large scans, reduce the selected duration for exploratory work or test fewer widths and phases. Restore the intended settings before reporting results. A coarser timeline changes bin appearance but preserves port totals.

In the second local synthetic series, 10 million events per file took about 2.70 s for Studio's 24 × 4 occupancy pass and about 398 MiB peak process memory for the measured analysis sequence. At 20 million per file it took 5.45 s and about 677 MiB. These warm-filesystem CPU measurements exclude the GUI. See [the benchmark report](docs/performance_benchmarks.md) for both versions and the actual conditions. Do not treat them as predicted ESRF acquisition timings.

### Troubleshooting

| Symptom | Check or action |
|---|---|
| Missing PyQt6, h5py or Matplotlib | Print `sys.executable`. The shell and PyCharm SDK may differ. Use the verified project interpreter. |
| Qt cannot open a display | Launch under a working desktop. For tests use `QT_QPA_PLATFORM=offscreen python -m unittest discover -v`. Offscreen does not give an interactive desktop. |
| Font raster overflow in custom launch code | Start via `main.py`. In this environment the Matplotlib font extension must load before Qt libraries. The UI package initializes it in that order. |
| Wrong schema, length, format or geometry | Verify a reconstructed-event export with a 1.x attribute and parallel arrays. Correct malformed files upstream. |
| Empty image or unexpectedly few counts | Check file role, time units, finite energies, flag semantics, selected interval, colormap and ROI placement. |
| Can't draw a rectangle | Turn off pan/zoom, wait for any worker to finish, update the camera and draw inside a loaded axes. Check for overlap or fixed-size overrun. |
| Controls changed but figure vanished | Invalidation removed an obsolete result. Calculate again. A figure style change alone should retain it. |
| Efficiency outside allowed domain | Review beta scaling, units, energy and acceptance. The lower tolerance endpoint must be strictly above 0.5. Avoid tuning unsupported inputs just to make inversion run. |
| No physical IFM value | Inspect signed I and B, denominator, file order, fluence, drift and pair selection. The software deliberately withholds invalid ratios. |
| Estimate exactly zero or one | Read raw estimates, number of bounded offsets and separate upper limit. Verify occupancy and effective sample size. |
| Labels overlap or outside legend is clipped | Increase manual dimensions, change margins or move the legend. Use an explicit saved size and inspect the exported output. |
| Timeline draw or save is slow | Fewer visible ports, wider bins or hiding error bars can reduce rendering cost. Numerical exports include all six ports. |
| File changed or vanished | Do not analyze files still being written. Reload a stable copy. Synthetic temporary paths disappear on close. |
| Job seems slow to cancel | Interruption occurs at cooperative checkpoints. An HDF5 call, NumPy operation, figure draw or final file replacement can finish first. |

## 12. Python API, development and verification

### Independent IFM calculation

From the project root this example needs no Qt application or figure. The arrays are synthetic counts.

~~~python
from analysis.ifm_efficiency import calculate_ifm_efficiency, third_blade_model

result = calculate_ifm_efficiency(
    [928, 25, 1141, 882, 839, 1195],
    [930, 395, 1052, 476, 224, 629],
    8.0, 8.0, third_blade_model(),
    ifm_port=2, paired_port=5, normalization="duration",
)
print(result["eta_corrected"], result["eta_corrected_sigma"])
~~~

### Reproduce the demo numerically

First run `python main.py --write-demo synthetic-example` once. This example uses separate data and selection objects to keep the analysis independent of widgets.

~~~python
from pathlib import Path
from core.models import Cuts
from core.session import Run, QuantumOptions, IFMOptions
from data_io.hdf5_reader import read_metadata
from data_io.roi_io import load_rois
from analysis.engine import AnalysisEngine
from analysis.workflows import quantum, timeline, ifm

folder = Path("synthetic-example")
rois, shared = load_rois(folder / "SYNTHETIC_rois.json")
runs = {}
for key in ("out", "in"):
    meta = read_metadata(folder / f"SYNTHETIC_object_{key}_parsed.h5")
    cuts = Cuts(meta.start_s, meta.end_s, 18.0, 30.0, True)
    runs[key] = Run(meta, cuts, tuple(rois[key]))

engine = AnalysisEngine()
q = quantum(engine, runs["out"], QuantumOptions())
joined = timeline(engine, runs, 1.0)
eff = ifm(engine, runs, IFMOptions())
print(q["histograms"][0][0]["counts"])
print(joined["out_counts"].sum(axis=1))
print(eff["n_ifm"], eff["bomb_observed"], eff["eta_corrected"])
~~~

`QuantumOptions.beta` and `IFMOptions.beta` take the actual dimensionless value. `QuantumOptions.tolerance` is a fraction. The UI alone converts scaled beta and percentage points. Treat returned cached arrays as read-only. Use a separate engine for concurrent work or serialize access to one instance. A progress callback takes one string and may raise `core.models.Cancelled` for cooperative interruption.

### How to extend the project

`core` owns records, units and validation. `data_io` owns the event schema, demo and ROI persistence. `analysis` owns scientific calculations and bounded reuse. `plotting` builds Matplotlib figures from results. `data_export` creates records and reports. `ui` owns the Qt shell, workers and tabs. `tests` and `benchmarks` exercise these layers. The [developer guide](docs/architecture.md) covers input snapshots, cache keys, result lifetimes and how to add another analysis.

For a new analysis, define the accepted population and units, write an independent hand-computable test, implement a pure kernel and then add the orchestration function, renderer and exporter. Add a Qt tab last. Give every new scientific input an explicit invalidation path and every display-only input a redraw path. Preserve historical outputs with documented versions when a methodology changes.

### Verification and further reading

~~~bash
python ifm_parsed_analysis.py --self-test
python main.py --self-test
python -m unittest discover -v
sha256sum -c docs/original.sha256
~~~

The tests generate synthetic files in temporary directories. The first command uses the untouched original. The new application has no runtime dependency on that script or the separate preprocessor. See the [verification report](docs/verification.md), [numerical baseline](docs/baseline.json), [source audit](docs/source_audit.md), [symbol inventory](docs/feature_inventory.md), [parity checklist](docs/feature_parity.md), [scientific reference](docs/scientific_models.md) and [review of assumptions and alternatives](docs/scientific_review.md). The latter distinguishes inherited limitations from software defects. No alternative estimator is enabled by this release.
