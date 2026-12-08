# BayesISOLA

BayesISOLA is a Python package for Bayesian centroid moment tensor (CMT) inversion based on the method of Vackář et al. (2017). It uses regional seismic waveforms to estimate the moment tensor, centroid location, origin-time shift and associated uncertainties.

This version extends the original BayesISOLA package with automated waveform acquisition and processing, station-dependent velocity models, adaptive centroid searches, waveform quality control, collective station jackknife analysis and optional automatic station pruning.

![Example CMT solution for earthquake 2026p530771](https://raw.githubusercontent.com/AaronJR474/BayesISOLA/master/readme_figures/cover.png)

## Installation

Requires Python 3.10 or newer. Python dependencies, including ObsPy >= 1.5, are installed automatically.

### PyPI

```bash
pip install BayesISOLA
```

To update an existing installation:

```bash
pip install --upgrade BayesISOLA
```

Windows and Linux (x86-64) binary wheels include the Axitra executables. No Fortran compiler is needed when installing a compatible wheel. Linux wheels may also be used under WSL. To require a binary wheel rather than build from source, use `pip install --only-binary=BayesISOLA BayesISOLA`.

### GitHub / source installation

Source installation requires Git, CMake and a compatible GNU Fortran compiler. On Ubuntu or WSL, install these with `sudo apt install gfortran git cmake`.

```bash
pip install git+https://github.com/AaronJR474/BayesISOLA.git
```

Alternatively, from a local copy of the repository:

```bash
pip install .
```

For source builds on Windows, a compatible MinGW/GNU Fortran toolchain must be available on `PATH`. Pre-built wheels are also available through [GitHub Releases](https://github.com/AaronJR474/BayesISOLA/releases) when provided for your platform.

## Quick start

The automated interface, `run_auto_cmt()`, handles station selection, waveform and response acquisition, preprocessing, Green's function calculation, CMT inversion and plotting. Waveforms can be downloaded from an FDSN service or supplied locally.

![Automated CMT workflow](https://raw.githubusercontent.com/AaronJR474/BayesISOLA/master/readme_figures/workflow.png)

The following example uses GeoNet waveforms for a New Zealand earthquake and a user-supplied layered velocity model (`crustal.dat`). Use an appropriate velocity model and frequency range for your region and earthquake magnitude.

```python
from BayesISOLA.workflows import run_auto_cmt

args = (
    "2026p530771",                     # Event ID
    "2026-07-16T09:14:54.328610Z",      # Origin time (UTC)
    167.68193, -45.03882,               # Longitude, latitude
    37.52, 5.9,                        # Depth (km), magnitude
)

options = dict(
    output_dir="output/2026p530771",
    crust_file="crustal.dat",
    client="GEONET",
    freqmin=0.02,
    freqmax=0.05,
    threads=4,
    plot=True,
)

run = run_auto_cmt(*args, **options)

print(run["results"]["summary"])
```

See the [automated CMT notebook](examples/run_auto_cmt_example.ipynb) for examples using 1-D and 3-D velocity models, local waveforms, and alternative Green's function configurations.

## Waveforms and station selection

Use `client` to specify an FDSN service or a sequence of services to query in order. If `max_radius_km=None`, the acquisition radius is determined from the earthquake magnitude. The waveform duration is calculated from the inversion requirements, including the pre-event noise window.

For existing local miniSEED and StationXML files, supply a station table:

```python
options.update(
    waveform_source="local",
    station_df="output/event/metadata/stations_downloaded.csv",
)
```

The station table must contain the corresponding waveform and response file paths. It can also be obtained using `get_mseed_stationxml()` in `BayesISOLA.workflows`.

### Channel and azimuth selection

```python
options.update(
    channels=("HH?", "BH?", "HN?", "BN?", "EN?"),
    channel_priority=("HH", "BH", "HN", "BN", "EN"),
    azimuth_control=True,
)
```

`channel_priority` determines the preferred channel family and can also be specified using magnitude- and distance-dependent rules. With `azimuth_control=True`, stations are selected using eight 45° sectors, with a maximum of two stations per sector and a minimum of three occupied sectors. These limits can be changed through an `azimuth_control` dictionary.

### Waveform quality control

Optional waveform QC identifies clipping, gaps, sustained flatlines and mouse disturbances. Clipping detection uses the USGS gmprocess ClipNet model on raw digitizer counts, before instrument response correction.

```python
options.update(
    waveform_qc={
        "enabled": True,
        "clipping": True,
        "ClipNet_extrapolation": False,
        "ClipNet_threshold": 0.2,
        "gaps": True,
        "flatline": True,
        "snr": False,
        "detect_mouse": True,
    },
    channel_fallback=True,
    azimuth_selection_after_qc=True,
    detect_mouse=True,
    mouse_s=70.0,
)
```

| Option | Description |
| --- | --- |
| `ClipNet_threshold` | Reject a candidate channel family when the clipping probability is at or above this value. Lower values reject more recordings. |
| `ClipNet_extrapolation` | Allow boundary-clamped ClipNet predictions outside the model's original magnitude and distance range. If disabled, these records have an undefined (`NaN`) clipping probability. |
| `snr` | Calculate band-limited SNR using theoretical P-wave arrival times. Used for diagnostics and optional ranking, not rejection. |
| `channel_fallback` | Try another available three-component channel family or location code when the preferred recording fails QC, or when another family retains more usable MouseTrap components. |
| `azimuth_selection_after_qc` | Apply sector limits after QC, giving priority to recordings with more usable components. |

#### MouseTrap

MouseTrap detects disturbances in individual waveform components. The top-level `detect_mouse` option controls whether the detector runs; the QC setting controls when it runs.

| Top-level `detect_mouse` | `waveform_qc["detect_mouse"]` | Behaviour |
| --- | --- | --- |
| `False` | Any | Disabled |
| `True` | `False` or QC disabled | Applied during inversion preprocessing |
| `True` | `True` with QC enabled | Applied before channel fallback and azimuth selection |

The latter allows stations or channel families with more usable components to be selected before inversion. MouseTrap results are cached for reuse when the waveform, response, event parameters and `mouse_s` are unchanged. Recordings without sufficient coverage or a suitable instrument response are reported as unevaluated.

`mouse_s=70.0` specifies the minimum pre-event waveform duration when MouseTrap is enabled. Noise covariance estimation may require a longer interval. Local recordings must already cover the required window.

QC decisions, including rejected channel families and clipping probabilities, are written to `metadata/download_log.csv`. MouseTrap diagnostics are saved in `metadata/mouse_qc.csv` when upstream QC is used.

### Manual station exclusions

Stations can be excluded before or after azimuthal selection:

```python
# Before selection: allow another station to take its place.
options["drop_stations"] = {"before": ("NZ.PSF.10",), "after": None}

# After selection: remove the station without replacing it.
options["drop_stations"] = {"before": None, "after": ("NZ.PSF.10",)}
```

A station ID or list of IDs passed directly to `drop_stations` is equivalent to a `before` exclusion. Use `NET.STA` or `NET.STA.LOC` to avoid ambiguous station codes. Both stages can be combined, provided the final network satisfies the minimum station and sector requirements.

## Velocity models and Green's functions

Axitra is the default Green's function (GF) backend. Use `crust_file` for a native layered model, or `velocity_model` for a 1-D pandas DataFrame or a prepared `gf_helpers.VelocityGrid3D` object.

For 3-D velocity grids, the default is to extract a vertical profile at the event epicentre. Station-dependent models can instead be extracted at each receiver:

```python
gf_options = {"grid": "station"}
```

Or sampled along each event-to-station path:

```python
gf_options = {
    "grid": "path",
    "path_spacing_km": 2.0,
    "path_profile": "mean",
}
```

The path profile can be the `mean`, `median`, `p05` or `p95` of the sampled profiles at each depth. These are station-dependent layered models, not fully 3-D wave propagation simulations. See [gf_helpers](docs/BayesISOLA.gf_helpers.rst) for velocity-grid construction and profile extraction.

EarthScope Syngine is also supported through `gf_source="syngine"` and, for example, `gf_options={"model": "ak135f_5s"}`. Local crustal models are not used with Syngine.

### Reusing Green's functions

| `use_precalculated_Green` | Behaviour |
| --- | --- |
| `False` | Recalculate GFs. |
| `"auto"` (default) | Reuse compatible GFs; calculate missing or incompatible GFs. |
| `True` | Require a complete compatible GF cache. |

GFs are calculated in an event-specific working directory (`<output_dir>/green`). A shared `gf_store_dir` can be used to retain compatible GFs between inversions of the same event, including station-pruning trials.

## Inversion settings

### Frequency range

`freqmin` and `freqmax` define the requested inversion frequency band in Hz. The upper frequency limit at a station also depends on its hypocentral distance, using the specified number of wavelengths and characteristic S-wave velocity:

```python
options.update(
    freqmin=0.02,
    freqmax=0.05,
    wavelengths=5,
    s_velocity=3000.0,  # m/s
)
```

Set `wavelengths=None` to use the requested band without the distance-dependent cap. Stations with no usable frequency interval are excluded. Requested and effective frequency limits are recorded in `metadata/station_selection.csv`.

### Centroid search and uncertainty

The centroid grid is constructed around the supplied hypocentre using the location uncertainty, depth limits, grid spacing and estimated rupture length. Explicit grid bounds may also be supplied.

Adaptive search can enlarge the grid when a solution is on its spatial boundary and/or refine the grid spacing. For example, to allow up to three expansions without refinement:

```python
options.update(
    location_unc_km=6.0,
    step_x_km=1.0,
    step_z_km=1.0,
    time_unc_s=4.0,
    max_grid_points=5000,
    adaptive_grid_search={
        "adaptive_grid": True,
        "adaptive_refine_factor": 0,
        "adaptive_max_expansions": 3,
        "adaptive_max_total_reruns": 3,
        "adaptive_max_grid_points": 20000,
    },
)
```

The total rerun limit covers both expansions and refinements. `max_grid_points` is an approximate initial grid-size target; the requested spacing may be coarsened to meet it. A persistent boundary solution should be reviewed rather than assumed to improve with further expansion.

The inversion uses noise covariance weighting by default (`covariance="noise"`). Set `crosscovariance=True` to include covariance between components at a station, or `covariance="none"` for an unweighted inversion. Set `deviatoric=True` to constrain the moment tensor to its deviatoric part.

The discrete space-time posterior is calculated on the final grid. Optional moment tensor uncertainty samples can be obtained by setting `n_uncertainty=1000`, for example. `uncertainty_scale="residual"` scales the likelihood and conditional moment tensor covariance using the preferred-cell residual variance; the default `"fixed"` retains the native covariance scale.

## Station jackknife analysis

The jackknife assesses how sensitive the inversion is to changes in the station network. Set `station_jackknife=True` to enable it, or supply a dictionary to change the defaults:

```python
options["station_jackknife"] = {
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

The analysis consists of:

- **Leave-one-station-out (LOO):** omit each active station and repeat the inversion on the final centroid/time grid. Record the moment tensor, centroid, fit to the retained stations and prediction error at the omitted station.
- **Collective jackknife:** compare the LOO moment tensors using Kagan angles and normalized full-tensor distances. Identify compact mechanism groups and assess whether a dominant group is supported by the available omissions.
- **Informed networks:** evaluate selected single-station and joint omissions motivated by residuals, mechanism sensitivity and improvements in retained-network fit. A gain of 0.25 percentage points in common-network VR is one of the screening criteria, not a statistical significance threshold.
- **Conditional jackknife:** where warranted, repeat LOO within a leading two-station omission network to investigate a third omission. There is no exhaustive subset search.

Set `reserve_station_gf=True` to calculate GFs for eligible reserve stations (Axitra only). This allows the jackknife to investigate replacing an omitted station as well as removing it. Reserve stations do not contribute to the baseline solution or its conventional LOO ensemble. Substitution calculations require compatible GFs and station-wise covariance statistics.

The jackknife reuses the final grid and available GFs; it does not trigger another adaptive search. Its results are diagnostics of station-network sensitivity, not a measure of absolute source accuracy. The baseline solution is retained and no station is automatically removed by `run_auto_cmt()`.

## Automatic station pruning (optional)

`BayesISOLA.cmt_prune.auto_prune()` uses the jackknife results to investigate alternative station networks. It is intended for cases where one or more observations may be adversely influencing the CMT solution.

Using the event arguments and options from the quick start, enable the jackknife and retain GFs before calculating the baseline:

```python
from BayesISOLA.cmt_prune import auto_prune

options.update(
    station_jackknife={
        "jackknife_min_stations": 4,
        "consensus_values": {"min_valid_loo": 5},
        "reserve_station_gf": True,
    },
    gf_store_dir="output/2026p530771/gf_store",
)

run = run_auto_cmt(*args, **options)
decision, trials, trial_work = auto_prune(args, options, vr_target=0.70)

print(decision)
```

This configuration requires at least four retained stations per omission and five valid LOO solutions for consensus. The baseline must have no manual station exclusions. Pass the original event arguments and options to `auto_prune()` and retain the baseline waveforms, metadata and GFs until the trials are complete.

The procedure skips routine pruning when baseline variance reduction (VR) exceeds the target (70% by default). Otherwise, it selects an informed omission or substitution and performs a full inversion of that network. Preference is given to removing fewer stations when the target can be reached. If the first trial is not acceptable, a second distinct network may be tested. The procedure stops at the first supported alternative, with no recursive pruning.

Trial acceptance considers waveform fit and mechanism support. For a substantially changed source, comparable held-out station prediction errors provide an additional check: a trial is rejected if both mean and median error comparisons deteriorate. A better-supported mechanism may be preferred even if its overall VR is lower. No external moment tensor catalogue is required.

![Example of automatic station pruning](https://raw.githubusercontent.com/AaronJR474/BayesISOLA/master/readme_figures/pruning_example.png)

*Event 2020p147099: omission of station DCZ improves waveform fit, mechanism consensus and prediction of the retained stations.*

The preferred solution is recorded in `pruning_decision.csv`. A directory of `.` denotes the baseline; `candidate_Cxx/` denotes a trial. All executed trials are recorded in `pruning_trials.csv`. The returned `trial_work` contains metadata for managing trial working directories. The baseline and any rejected alternatives are preserved, and no files are deleted by `auto_prune()`.

Pruning is optional: users may instead review the jackknife tables and manually select a network using `drop_stations`. See [auto_prune](docs/BayesISOLA.cmt_prune.rst) for the acceptance criteria and output fields.

## Results and diagnostics

`run_auto_cmt()` returns a dictionary containing the native BayesISOLA objects and output tables. For example:

```python
results = run["results"]
centroid = results["centroid"]
summary = results["summary"]
station_fit = results["station_fit"]
```

The event output directory contains the moment tensor, centroid and station/component fit tables, posterior diagnostics, grid-boundary checks and, when enabled, uncertainty samples and jackknife results.

The main station-network diagnostics are:

| File | Contents |
| --- | --- |
| `metadata/station_selection.csv` | Station inventory, selection status, frequency limits and GF availability. |
| `results/station_jackknife.csv` | Individual LOO solutions, held-out residuals and mechanism-group membership. |
| `results/jackknife_pairwise.csv` | Pairwise Kagan angles and tensor distances between LOO solutions. |
| `results/jackknife_summary.csv` | Consensus support, mechanism variability, station-energy concentration and informed-network counts. |
| `results/jackknife_combinations.csv` | Computed omission and substitution networks and their solutions. |
| `results/conditional_station_jackknife.csv` | LOO diagnostics within the reduced network, if evaluated. |
| `results/conditional_jackknife_pairwise.csv` | Pairwise comparisons within the reduced network. |
| `results/conditional_jackknife_summary.csv` | Consensus and variability of the reduced network. |

VR in the CSV files is expressed as a fraction (0.70 = 70%).

`plot_preset="summary"` produces the main diagnostic figures; `"full"` adds the original BayesISOLA plot suite. Set `html_output=True` for the native HTML report (`index.html`) or `write_report=True` for the automated workflow report (`report.html`).

## Examples and documentation

The original BayesISOLA interface remains available for users who prefer to configure each stage of the inversion separately. The repository includes runnable examples:

```bash
python examples/example_2_SAC.py
python examples/example_2_fdsnws.py
```

The SAC example includes waveform and response files. Further examples and API documentation:

- [Automated CMT notebook](examples/run_auto_cmt_example.ipynb)
- [Waveform acquisition and automated inversion](docs/BayesISOLA.workflows.rst)
- [Velocity models and Green's functions](docs/BayesISOLA.gf_helpers.rst)
- [Automatic station pruning](docs/BayesISOLA.cmt_prune.rst)
- [Original BayesISOLA documentation](https://geo.mff.cuni.cz/~vackar/BayesISOLA/)

## References and attribution

This package is derived from the [original BayesISOLA project](https://github.com/vackar/BayesISOLA) developed by Jiří Vackář and collaborators.

Vackář, J., Burjánek, J., Gallovič, F., Zahradník, J., and Clinton, J. (2017). Bayesian ISOLA: new tool for automated centroid moment tensor inversion. *Geophysical Journal International*, 210(2), 693–705.

For waveform clipping detection, please also cite Kleckner, J. K., Withers, K., Thompson, E. M., Rekoske, J. M., Wolin, E., and Moschetti, M. P. (2022). Automated Detection of Clipping in Broadband Earthquake Records. *Seismological Research Letters*, 93(2A), 880–896. [doi:10.1785/0220210028](https://doi.org/10.1785/0220210028). ClipNet uses the trained coefficients and features from [USGS gmprocess](https://code.usgs.gov/ghsc/esi/groundmotion-processing); see [upstream attribution](BayesISOLA/data/nn_clipping/UPSTREAM.md).

## License

[GNU General Public License v3.0](LICENSE).
