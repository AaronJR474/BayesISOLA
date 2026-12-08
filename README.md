# BayesISOLA

BayesISOLA is an independently maintained Python package for centroid moment-tensor inversion based on the Bayesian ISOLA methodology of Vackář et al. (2017). The original BayesISOLA inversion and Axitra algorithms are retained, while the maintained version adds modern packaging, automated inversion workflows, reusable velocity-model and Green's-function utilities, and improved results handling. Version 0.4.0 adds opt-in waveform quality control, collective station-jackknife diagnostics and optional automatic network selection.

![Example CMT solution for earthquake 2026p530771](https://raw.githubusercontent.com/AaronJR474/BayesISOLA/master/readme_figures/cover.png)

## Installation

BayesISOLA requires Python 3.10 or newer and ObsPy 1.5 or newer. A clean virtual environment is recommended. The published package is available on [PyPI](https://pypi.org/project/BayesISOLA/).

```bash
python -m pip install --upgrade pip
python -m pip install --upgrade --only-binary=BayesISOLA BayesISOLA
```

To reproduce version 0.4.0 once published:

```bash
python -m pip install --only-binary=BayesISOLA BayesISOLA==0.4.0
```

Binary wheels are intended for Windows x86-64 and Linux x86-64 (including WSL, subject to the wheel's glibc requirement). They contain the Axitra `gr_xyz` and `elemse` executables and the required bundled runtime libraries. A Fortran compiler, CMake and MinGW are not needed to install a compatible release wheel. The `--only-binary` option avoids an unexpected native source build on unsupported platforms. Alternatively, download a compatible wheel from [GitHub Releases](https://github.com/AaronJR474/BayesISOLA/releases) and install that file with `python -m pip install <wheel-file>` (substitute the actual filename).

Verify the installed version and the availability of the native executables:

```bash
python -c "from importlib.metadata import version; from BayesISOLA._paths import axitra_executable; print(version('BayesISOLA')); print(axitra_executable('gr_xyz')); print(axitra_executable('elemse'))"
```

### Installation from source

A complete checkout, including `fortran/axitra/`, is required. Source installation automatically builds Axitra with CMake and `scikit-build-core`. On Ubuntu/WSL:

```bash
sudo apt update
sudo apt install -y gfortran git cmake
python -m pip install "git+https://github.com/AaronJR474/BayesISOLA.git"
```

From a local checkout:

```bash
python -m pip install .
```

On Windows, source builds require a compatible GNU Fortran/MinGW toolchain on `PATH`; otherwise use the wheel or WSL. Other platforms require their own source-build validation. See [release validation](VALIDATION.md) for native and installed-wheel checks. Python 3.10–3.14 is the intended release test matrix, not an assertion that all v0.4.0 wheels have already passed.

## What is new in this maintained version?

The scientific basis remains the original Bayesian ISOLA formulation and the inherited Git history is preserved. The maintained version adds the following user-facing and infrastructure improvements.

### Packaging and portability

- Modern `pyproject.toml` packaging using `scikit-build-core` and CMake.
- Pre-built Windows x86_64 and manylinux x86_64 wheels with Axitra included.
- Axitra executables are installed under `BayesISOLA/_bin` rather than expected in a writable source-tree `green/` directory.
- Each inversion uses an event-specific writable Green's-function workspace, `<outdir>/green`, preventing mutable inversion products from being written into the installed package.
- Runtime Python dependencies are installed by pip.
- Example scripts use paths relative to their own location and can be launched from any working directory in a source checkout.

### Automated CMT workflow

`BayesISOLA.workflows` adds a higher-level operational layer while retaining the native BayesISOLA objects and inversion routines. The main entry point is:

```python
from BayesISOLA.workflows import run_auto_cmt
```

`run_auto_cmt()` can coordinate the complete inversion sequence:

1. event definition and source-time function;
2. station discovery or loading of an existing station table;
3. magnitude- and distance-dependent channel-family selection, explicit station drops and optional azimuthal thinning;
4. FDSN waveform/response acquisition or reuse of local miniSEED + StationXML;
5. magnitude-dependent station-radius and waveform-window selection;
6. BayesISOLA waveform quality control and preprocessing;
7. automatic space-time centroid-grid construction;
8. velocity-model preparation and Green's-function calculation/reuse;
9. noise covariance weighting or the unweighted BayesISOLA branch;
10. native full or deviatoric moment-tensor inversion;
11. optional bounded Axitra adaptive-grid expansion/refinement;
12. exact final-grid discrete posterior construction and conditional moment-tensor uncertainty sampling;
13. optional exact fixed-grid leave-one-station-out robustness diagnostics;
14. curated result tables, diagnostic figures, native HTML and workflow-level HTML reporting.

Remote acquisition supports ordered FDSN-client fallback. Local and remote waveform branches converge on the same local-data loading and inversion path. The native BayesISOLA point-source inverse problem remains unchanged; release 0.4.0 adds opt-in waveform QC and channel-selection improvements.

![Automated inversion and optional station-network selection](https://raw.githubusercontent.com/AaronJR474/BayesISOLA/master/readme_figures/workflow.png)

### Waveform QC, channel fallback and MouseTrap (0.4.0)

`BayesISOLA.waveform_qc` adds optional raw-count quality checks before final
channel/station selection. Clipping uses USGS **gmprocess** ClipNet with the
original trained coefficients and the MaxAmp, Histogram and Ping indicators,
without installing `gmprocess`. Apply it to **raw digitizer counts**, before
response correction. Other checks identify waveform gaps and sustained active
flatlines. The theoretical-P-based, band-limited SNR is a **diagnostic and
optional ranking aid**, not a rejection criterion.

```python
options.update(
    waveform_qc={
        "enabled": True,
        "clipping": True,
        "ClipNet_extrapolation": False,
        "ClipNet_threshold": 0.2,  # reject when ClipNet probability >= cutoff
        "gaps": True,
        "flatline": True,
        "snr": False,
        "detect_mouse": True,  # upstream native MouseTrap during QC
    },
    channel_fallback=True,
    azimuth_selection_after_qc=True,
    detect_mouse=True,  # master switch: False disables MouseTrap everywhere
    mouse_s=70.0,  # minimum seconds before origin, both MouseTrap modes
    channels=("HH?", "BH?", "HN?", "BN?", "EN?"),
    channel_priority=("HH", "BH", "HN", "BN", "EN"),
)
```

#### ClipNet applicability and channel fallback

`ClipNet_threshold=0.2` (default, matching USGS gmprocess) controls the
probability cutoff used to reject a candidate channel family. Raising the
threshold rejects fewer recordings; lowering it rejects more. It does not
change the neural-network predictions. Each evaluated candidate's probability,
threshold and QC decision are recorded in `metadata/download_log.csv`, including
families rejected before fallback selects a usable alternative. The same table
is available as `run["download_log"]`. Records outside the supported model
range have `NaN` probability when `ClipNet_extrapolation=False`.

`ClipNet_extrapolation=False` (default) skips neural-network classification
outside its original event-magnitude and epicentral-distance domain. The
reported clipping probability is `NaN` and the record is **unevaluated by
ClipNet**, not definitively unclipped. Set it to `True` to reproduce USGS's
boundary-clamped prediction beyond the domain. Raw clipping-feature flags
remain available for diagnostics. This distinction matters for regional
catalogues that include distant stations.

With `channel_fallback=True`, acquisition can try another available, complete
three-component family (also at another FDSN location code within the same
`NET.STA`) if the preferred family's raw QC fails. An alternative that retains
more usable MouseTrap components may be preferred even if the original family
passed ClipNet. `azimuth_selection_after_qc=True` applies the eight-sector
limits after QC and ranks retained components before the normal channel/distance
priority. A persistent `drop_stations` list ignores absent stations but still
raises for genuinely ambiguous bare station codes. No new continuous station
quality score is introduced.

#### Native MouseTrap placement and reuse

There is **one native MouseTrap algorithm**, not two independent detectors.
Top-level `detect_mouse` continues to control whether MouseTrap runs at all,
with its historical default of `True`. Its placement is controlled inside
`waveform_qc`, without a separate `mouse_stage` argument:

| Configuration | Native MouseTrap behaviour |
| --- | --- |
| `detect_mouse=False` | Disabled everywhere, regardless of QC settings |
| `detect_mouse=True`, `waveform_qc=None` | Original downstream mode (legacy calls) |
| `detect_mouse=True`, `waveform_qc={"enabled": True, "detect_mouse": False, ...}` | Original downstream mode, with other raw QC enabled |
| `detect_mouse=True`, `waveform_qc={"enabled": True, "detect_mouse": True, ...}` | Upstream, before channel fallback and final azimuth selection |

**Why upstream?** In downstream mode, MouseTrap may exclude individual
components *after* the sector cap has already removed alternatives. Upstream
mode ranks channel families and stations using MouseTrap's actual surviving
component count. When upstream is selected, the original native detector runs
once on each eligible raw, response-attached candidate. Component decisions are
cached in the station metadata and `metadata/mouse_qc.csv` and are applied to
the loaded BayesISOLA station flags **without refitting**. A SHA-256-validated
`.mseed.mouse_qc.json` sidecar reuses results when the waveform, StationXML,
origin time, station distance **and `mouse_s`** are unchanged. When upstream
assessment is not possible (e.g. missing poles-and-zeros, insufficient waveform
coverage or unsuccessful fit), the status remains *unevaluated*, with the
component flags retained. This must not be interpreted as a successful clean
MouseTrap fit. Original downstream mode runs the native detector as before;
it does not perform upstream screening or substitute stored upstream flags.

`mouse_s=70.0` requests **at least 70 seconds before the origin in either
mode when top-level MouseTrap is enabled**. This is a user-configurable minimum,
not the final waveform duration: the automatic noise-covariance window may be
considerably longer. Changing `mouse_s` also changes the upstream pre-origin
coverage guard and invalidates the cached decision. Values shorter than 70 s
can reduce data acquisition but may weaken native MouseTrap fitting, whose
default early-onset search motivates the 70 s recommendation. Explicitly
supplied local waveform files cannot acquire missing pre-event data.

`MouseTrap.py` and its native numerical fitting thresholds remain unchanged.
Broadband (velocity-input) poles-and-zeros are used unchanged. For an
acceleration-input StationXML PAZ, a **temporary additional zero at the origin**
converts the synthetic response to the velocity convention expected by the
native disturbance template. The attached instrument response is never
modified, and instruments without a usable PAZ are not classified by MouseTrap.
The legacy downstream mode retains native MouseTrap fit figures; upstream mode
retains decisions and diagnostics without an additional plotting-only fit.

**Clipping reference:** Kleckner, J. K., Withers, K., Thompson, E. M.,
Rekoske, J. M., Wolin, E., & Moschetti, M. P. (2022), *Automated Detection of
Clipping in Broadband Earthquake Records*, *Seismological Research Letters*,
93(2A), 880–896, https://doi.org/10.1785/0220210028. Also acknowledge the
[USGS gmprocess implementation](https://code.usgs.gov/ghsc/esi/groundmotion-processing)
when using this port. Upstream source attribution and licence information are
recorded in `BayesISOLA/data/nn_clipping/UPSTREAM.md`.

#### Manual station exclusions before or after azimuth selection

`run_auto_cmt(drop_stations=None)` retains all available stations, as before.
A legacy station ID or list/tuple of IDs remains a **before-selection** exclusion.
For explicit control, supply a mapping:

```python
# Excluded stations can be replaced by another station in their azimuth sector.
drop_stations={"before": ("NZ.PSF.10",), "after": None}

# Remove a station only after sector ranking and the per-sector cap.
drop_stations={"before": None, "after": ("NZ.PSF.10",)}
```

A combined mapping may specify both stages. Unknown keys are rejected, and
nonexistent station IDs are ignored to support persistent event-catalogue
exclusion sets. Bare IDs are ambiguous if they refer to multiple networks.
`NET.STA` matches that station's location/channel families; `NET.STA.LOC`
restricts the match to the specified location. The early stage runs before
waveform acquisition and sector ranking, allowing alternative candidates.
The late stage acts **only on the selected network**, never backfills a sector,
and raises when the remaining station count or occupied-sector count violates
`azimuth_control`. The `metadata/station_selection.csv` audit distinguishes
`manual_drop` and `manual_drop_after`. The returned run mapping records the
requested staged drops under `run["drop_stations"]`.

`azimuth_selection_after_qc=True` is **different** from an `after` drop: it
changes when QC-informed sector ranking occurs, not when a manual exclusion
is applied. For reproducible baseline/pruned comparisons, use the legacy
exclusion list or the explicit `before` stage unless intentionally testing
the no-backfill `after` policy.

### Velocity models and Green's functions

`BayesISOLA.gf_helpers` provides reusable tools for working with depth-sampled 1-D profiles and tabular 3-D velocity models. A 3-D model can be prepared once and sampled repeatedly at individual locations or along event-to-station paths.

The automated workflow supports:

- an existing native BayesISOLA `crustal.dat`;
- a 1-D `pandas.DataFrame` velocity profile;
- a `gf_helpers.VelocityGrid3D` object;
- the native Axitra backend, which remains the default;
- the EarthScope Syngine backend through `gf_source="syngine"`.

For a 3-D velocity grid, Axitra may use:

```python
gf_options={"grid": "station"}
```

to extract a vertical model at each station, or:

```python
gf_options={
    "grid": "path",
    "path_spacing_km": 2.0,
    "path_profile": "mean",
}
```

to form a representative depth profile along each event-to-station path. `path_profile` may be `"mean"`, `"median"`, `"p05"` or `"p95"`.

These station/path models are **station-dependent 1-D approximations to a 3-D medium**, not fully 3-D Green's-function calculations.

Green's-function reuse is controlled consistently by `use_precalculated_Green`:

- `False`: force regeneration;
- `"auto"`: reuse compatible cached Green's functions and regenerate otherwise;
- `True`: require a complete compatible cache.

### Collective station jackknife and reserve receivers (0.4.0)

The existing `station_jackknife` option now includes collective mechanism
agreement and a bounded, evidence-informed examination of alternative networks.
These are diagnostics, not automatic station pruning or source selection.
For example:

```python
station_jackknife = {
    "jackknife_min_stations": 4,
    "consensus_values": {
        "min_frac": 2 / 3,
        "max_kagan_deg": 20.0,
        "strong_disagreement_deg": 40.0,
        "min_valid_loo": 6,
        "min_valid_frac": 2 / 3,
    },
    "reserve_station_gf": False,
}
```

Pass this mapping to `run_auto_cmt`. All values above are defaults when the
jackknife is enabled; partial mappings remain valid. `False` or `None` disables
the jackknife. The minimum station count applies to the remaining network.

**Conventional jackknife.** Each active station is omitted once without
replacement on the final converged centroid/time grid. Complete moment tensors
(in USE coordinates), centroid parameters, held-out residuals, conditioning
and common-retained-network fit changes are retained. Reserve receivers never
enter the baseline objective or the primary LOO population.

**Collective agreement.** Complete-linkage clustering of pairwise Kagan angles
identifies compact mechanism groups, with an actual member (medoid) representing
each group. A dominant group must meet the configured support and validity
criteria; ties, insufficient solutions and diffuse/competing groups do not
constitute consensus. Both valid- and attempted-omission support are reported.
The thresholds describe robustness to dependent network perturbations, not
statistical significance. Kagan orientation is undefined for degenerate axes;
normalized Frobenius tensor distances complement it for non-DC solutions.

**Informed networks.** Residual outliers, baseline/consensus disagreement and
strong omission sensitivity motivate a limited set of individual or joint
omission hypotheses. When consensus is absent, coherent competing groups can
motivate representative alternatives; diffuse or insufficient evidence need
not produce any candidates. The bounded scan admits retained-network VR gains of at least 0.25 percentage
points (`0.0025` in fraction units), alongside existing residual-outlier and
mechanism-sensitivity evidence. At most four individual hypotheses and six
pairs are examined when supported by the diagnostics. A leading eligible
omission pair may receive a second conventional jackknife on the same cached
grid, with up to four third-omission alternatives. The scan stops there: no
recursive fourth omission or exhaustive subset search. All candidate omissions
are expressed relative to the original active network. Conditional diagnostics
are separate from the primary LOO ensemble. The real sector selector predicts
before-drop substitutions and checks minimum station and sector requirements;
energy concentration and azimuthal gap are reported, not new hard thresholds.
These are diagnostic heuristics, not acceptance criteria or a claim of optimality.

**Reserve Green's functions.** With `reserve_station_gf=True`, Axitra also
prepares GFs for eligible, prepared reserve receivers during the initial GF
stage. Reserve observations do not contribute to the baseline or conventional
jackknife. Where compatible GFs and station-wise covariance/normal-equation
blocks are available, informed substitution networks are evaluated on the
same final grid. Otherwise the predicted network and a reason for not solving
it are reported. The implementation checks that active normal equations are
unchanged before accepting reserve statistics. This diagnostic does not expand
the grid, reacquire waveforms or trigger another Axitra calculation. It is
currently limited to the supported station-block covariance pathway.

The default is `False`: precomputing every reserve can be expensive, especially
if the common sampling, GF duration or integration domain changes. The option
is Axitra-only. Reserve coverage is for the current receiver/grid configuration;
reuse in a later call also requires retained compatible files and matching
numerical parameters. Preserve the event output and/or `gf_store_dir` for
subsequent calls. A fresh adaptive grid or incompatible `tl`, `nfreq`, `xl`,
model, sampling or source-time function can require additional GFs. Native
reuse and runtime should be checked on a real event before a large batch.

The user remains in control: inspect the diagnostics, then optionally run
`drop_stations={"before": (...), "after": None}` to permit replacements, or
`drop_stations={"before": None, "after": (...)}` for an omission without
replacement. No alternative is automatically selected by `run_auto_cmt`; the optional `auto_prune` function below is independent.

| File | Contents |
| --- | --- |
| `metadata/station_selection.csv` | Extended inventory: active/reserve eligibility, ranks, preparation, sampling and GF coverage |
| `results/station_jackknife.csv` | Existing individual LOO results plus complete tensors, group membership and predicted replacements |
| `results/jackknife_pairwise.csv` | Unique LOO pairs: Kagan angle, tensor distance, magnitude, space/time differences |
| `results/jackknife_summary.csv` | Validity, group support, tensor variability, energy concentration, conditional parent and informed-network counts |
| `results/jackknife_combinations.csv` | Informed omission/substitution results, complete original-network omission sets and conditional parent; explicit unsolved status when necessary |
| `results/conditional_station_jackknife.csv` | LOO diagnostics within the leading reduced pair network, when evaluated |
| `results/conditional_jackknife_pairwise.csv` | Pairwise mechanism comparisons for that reduced network |
| `results/conditional_jackknife_summary.csv` | Separate conditional support and variability summary |

The primary and available conditional jackknife tables are also returned under `run["results"]` using their
filename stems. `run["station_selection"]` exposes the selection inventory.
VR in the diagnostic tables is a fraction, not a percentage. Unsolved networks
and undefined consensus distances remain missing rather than being replaced
with zero. `run["gf"]["numerical_configuration"]` records the GF configuration.

### Optional automatic station-network selection (0.4.0)

`BayesISOLA.cmt_prune.auto_prune` is an opt-in downstream function. The ordinary
inversion never automatically changes the active network after solving it.
Users can inspect the above tables, perform their own before/after reruns, or
use the following bounded procedure after a successful **unpruned** baseline.

```python
from BayesISOLA.workflows import run_auto_cmt
from BayesISOLA.cmt_prune import auto_prune

# Supply the original six positional event arguments and keyword options.
args = (event_id, origin_time, lon, lat, depth_km, magnitude)
options = dict(
    output_dir="output/event",
    crust_file="crustal.dat",
    gf_store_dir="output/event/gf_store",
    station_jackknife={
        "jackknife_min_stations": 4,
        "consensus_values": {"min_valid_loo": 5},
        "reserve_station_gf": True,
    },
)
run = run_auto_cmt(*args, **options)
decision, trials, trial_work = auto_prune(args, options, vr_target=0.70)
```

The example uses the tested five-valid-LOO override; the ordinary jackknife
default is six. At least four stations remain in each omission in this
configuration; a network with at least five active stations can be assessed.
Set `client` or use `waveform_source="local"` with a supplied station table as
appropriate. Preserve the original waveforms, metadata and shared GF store
until trials finish. Keep `args` and `options` unchanged between the calls.

The procedure skips routine trials for baseline VR > 70%, otherwise shortlists
up to two computed networks. Prefer minimal sufficient pruning when the VR
target is attainable. A full rerun of the leading network is evaluated first;
a second distinct hypothesis is executed only if the first is not acceptable.
Both refer to the original baseline, with no recursive pruning. The actual
network, retained components, weights and frequency/sampling metadata must
satisfy compatibility checks. A trial must have compact mechanism consensus.
Changed sources also require supporting fit/robustness evidence; deterioration
of both comparable held-out residual summaries vetoes adoption. Unavailable
comparisons are reported, not treated as positive evidence. The preferred
network may have lower VR if the alternative source is better supported.

![Example of a station omission and its held-out predictive support](https://raw.githubusercontent.com/AaronJR474/BayesISOLA/master/readme_figures/pruning_example.png)

*Example from the independent validation set, event 2020p147099. The DCZ-only
omission was selected by the internal policy, without reference to another
moment tensor. VR and held-out station prediction improve while consensus
becomes more compact. This is one example, not a universal performance claim.*

`pruning_decision.csv` records the preferred directory (`.` for the baseline),
VR, network changes, mechanism support and location limitations.
`pruning_trials.csv` records each executed trial and comparison. Candidate
inversions live under `candidate_Cxx/`; `trial_work` contains lightweight
metadata for caller-managed cleanup. The original baseline and rejected
alternatives remain available. The module does not delete files, download an
external moment tensor, or certify absolute source accuracy. The original
reference-independent policy and its limits are documented in
[`docs/BayesISOLA.cmt_prune.rst`](docs/BayesISOLA.cmt_prune.rst).

### Frequency and adaptive-grid controls

`freqmin` and `freqmax` specify the requested inversion band. The default
`wavelengths=5` and `s_velocity=3000.0` m/s impose a station-distance-dependent
upper frequency limit. Use `wavelengths=None` to disable this cap. Empty or
unsupported station bands are audited rather than silently widened. The
requested and effective frequency bounds are saved with the station inventory.

Adaptive expansion increases the search extent; refinement reduces spacing.
`adaptive_max_expansions` and `adaptive_max_refinements` are per-operation
limits. `adaptive_max_total_reruns` limits their sum. For example, three
expansions without refinement require both limits to be set explicitly:

```python
adaptive_grid_search = {
    "adaptive_grid": True,
    "adaptive_refine_factor": 0,
    "adaptive_max_expansions": 3,
    "adaptive_max_total_reruns": 3,
    "adaptive_max_grid_points": 20000,
}
```

The initial point target (`max_grid_points`) can coarsen the requested grid
spacing. The adaptive budget is separate. A boundary-limited solution is a
warning about search/model/data constraints, not a guarantee that further
expansion will improve the source. No default adaptive settings are changed.

### Acquisition and sampling reliability (0.4.0)

Transient FDSN errors (including HTTP 429, 500, 502, 503, 504, connection and
read failures) use bounded retries with exponential backoff and jitter, using
the existing `max_download_attempts` and `download_retry_wait_s` controls.
Client initialization and station discovery are included. Genuine no-data or
permanent request errors are not treated as transient. Successful station
acquisitions survive retry rounds. Calls made outside BayesISOLA, such as an
external catalogue request, require their own retry policy.

Sampling is checked using actual rates and the inversion band, not a blanket
LH exclusion. The native working-rate target requires at least eight samples
per shortest inverted period. Response-corrected rates that cannot share an
adequate integer-decimation rate are aligned with anti-alias filtering. An
odd signal decimation factor requires special handling of the twice-working-rate
noise window; the signal window is rebuilt from its original corrected samples.
This avoids zero-step slicing without lowering the requested frequency band.
Preflight failures attributable to a particular receiver are audited and the
network is reselected before GF calculation. The requested band and existing QC
thresholds remain unchanged. Numerical GF failures and incomplete payloads are
checked before inversion; automatic reuse can repair an invalid cache once.

### Results and diagnostics

The automated workflow retains the native BayesISOLA solution objects but also exposes a curated results layer containing:

- centroid location, source-time shift and moment-tensor/source summaries;
- per-station and per-component fit information;
- the exact final-grid discrete space-time posterior and posterior diagnostics;
- optional conditional moment-tensor uncertainty samples and diagnostics;
- adaptive-grid search history and active-boundary diagnostics;
- station-selection audit information and optional exact fixed-grid station jackknife results;
- output paths, diagnostic figure paths and Green's-function backend/cache metadata in `run["gf"]`.

`plot_preset="summary"` writes the maintained workflow diagnostic suite, while `plot_preset="full"` additionally requests the historical native BayesISOLA plot suite. `html_output=True` independently writes the native BayesISOLA `index.html` using its original complete plotting defaults; `write_report=True` writes the curated `report.html`.

### Validation and release testing

Development and independent forward tests use the same reference-independent
pruning code. On 20 independently selected earthquakes, the new baseline and
optional pruning gave median Kagan discrepancies to an external catalogue of
20.52° and 22.51°, respectively, while mean VR increased from 47.21% to 54.07%.
The external catalogue is a comparison, not ground truth or an algorithm input.
The results support an optional network preference, not universal improvement
in source accuracy. See [VALIDATION.md](VALIDATION.md) for test coverage,
limitations and the pre-release gates.

## Quick start

### Native BayesISOLA interface

The historical interface remains available:

```python
import BayesISOLA

inputs = BayesISOLA.load_data(outdir="output/event")
inputs.read_event_info("event.isl")
inputs.set_source_time_function("triangle", 2.0)
inputs.read_network_coordinates("network.stn")
inputs.read_crust("crustal.dat")
```

### Automated workflow

A minimal Axitra-backed automated run using an existing BayesISOLA crustal model has the form:

```python
from BayesISOLA.workflows import run_auto_cmt

run = run_auto_cmt(
    event_id="event_id",
    origin_time="2026-01-01T00:00:00Z",
    event_lon=0.0,
    event_lat=0.0,
    event_depth_km=10.0,
    magnitude=5.0,
    output_dir="output/event_id",
    crust_file="crustal.dat",
)
```

The returned dictionary retains the native BayesISOLA objects together with acquisition, Green's-function, processing, result and output metadata.

For a more complete example, including `run_auto_cmt()` and multiple velocity-model/Green's-function choices, see:

```text
examples/run_auto_cmt_example.ipynb
```

## `BayesISOLA.workflows`

`workflows.py` is the operational automation layer. It does not replace the BayesISOLA inversion; it prepares inputs, calls the native processing/inversion machinery and organizes the outputs.

Its public helpers cover four main areas:

- **Station and waveform acquisition:** `get_max_radius`, `discover_stations`, `get_network_file`, `write_network_file`, `get_mseed_stationxml`, `get_waveform_window`, `load_streams_fdsnws_auto`, and `load_streams_local`.
- **Quality control and grid diagnostics:** `plot_waveform_section`, `plot_station_section`, `suggest_depth_limits`, `diagnose_grid_edge`, adaptive-search controls, azimuth controls and station jackknife diagnostics.
- **Results extraction and reporting:** `extract_station_fit_df`, `extract_centroid_location`, `extract_solution_summary`, `extract_uncertainty_df`, `write_solution_outputs`, the maintained diagnostic plotting functions, and the curated HTML report.
- **End-to-end orchestration:** `run_auto_cmt`, `PLOT_PRESETS`, independent native `html_output`, and workflow-level `write_report`.

See [`docs/BayesISOLA.workflows.rst`](docs/BayesISOLA.workflows.rst) for a fuller description and the generated API reference.

## `BayesISOLA.gf_helpers`

`gf_helpers.py` is the velocity-model preparation and interoperability layer used by the automated Green's-function workflow.

The principal public interfaces are:

- `VelocityGrid3D`: prepared rectilinear, triangulated or rotated-rectilinear 3-D velocity model with repeated profile extraction.
- `build_regular_velocity_grid`: validates a tabular 3-D model and constructs the appropriate interpolation representation.
- `VelocityGrid3D.extract_profile`: extracts a vertical profile at a physical location.
- `get_profile_from_path`: samples a path through the 3-D model and returns the individual samples, depth-wise summary statistics and a layered model.
- `profile_to_pyfk_layers`: converts a depth-sampled profile to piecewise-constant layers.
- `layers_to_pyfk_array` and `make_pyfk_model`: lower-level pyFK model conversion utilities.
- `write_mttime_herrmann_sac`: interoperability utility for writing Herrmann-basis Green's functions.

For ordinary BayesISOLA use, the velocity-grid/profile utilities are the most relevant; the pyFK/MTtime conversion functions are lower-level interoperability helpers retained by the module.

See [`docs/BayesISOLA.gf_helpers.rst`](docs/BayesISOLA.gf_helpers.rst) for details and the generated API reference.

## Examples

The source repository contains:

```bash
python examples/example_2_SAC.py
python examples/example_2_fdsnws.py
```

The SAC example includes its waveform and response files under `examples/input/example_2_SAC`.

The notebook:

```text
examples/run_auto_cmt_example.ipynb
```

demonstrates the higher-level automated CMT workflow and the available velocity-model and Green's-function configurations.

## Repository layout

```text
BayesISOLA/                 Python package
BayesISOLA/_bin/            Installed Axitra executables in wheel/source builds
BayesISOLA/resources/       Runtime static resources
fortran/axitra/             Axitra Fortran build sources
examples/                   Runnable scripts, notebook and example inputs
docs/                       Sphinx documentation
readme_figures/              README figures and reproducible schematics
tests/                      Packaging, path and numerical regression tests
CMakeLists.txt              Axitra build definition
pyproject.toml              Python build and package metadata
```

## Project history and attribution

This repository is an independently maintained development derived from the original BayesISOLA project developed by Jiří Vackář and collaborators. The inherited Git history is preserved for scientific attribution and provenance.

- [Original BayesISOLA repository](https://github.com/vackar/BayesISOLA)
- [Jiří Vackář's legacy BayesISOLA documentation](https://geo.mff.cuni.cz/~vackar/BayesISOLA/)

The legacy documentation is useful for the original method, module organization and historical source-install procedure. Installation and maintained-version features should follow this repository's current documentation.

## Reference

J. Vackář, J. Burjánek, F. Gallovič, J. Zahradník, and J. Clinton (2017), *Bayesian ISOLA: new tool for automated centroid moment tensor inversion*, Geophysical Journal International, 210(2), 693–705.

## License

The repository distributes the GNU General Public License, version 3 text in `LICENSE`.
