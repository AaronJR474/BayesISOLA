# Changelog

All notable changes to BayesISOLA are documented in this file.

## [0.4.0] - Unreleased

### Optional automatic CMT pruning

- Add `BayesISOLA.cmt_prune.auto_prune` as an explicit post-inversion operation.
  Uses computed collective candidates and stops at the first acceptable full
  trial (at most two, both relative to the original network). Does not call an
  external CMT catalogue or automatically alter `run_auto_cmt`.
- Verify network, retained component/weight/frequency/sampling consistency,
  compact consensus and, for changed sources, comparative held-out errors.
  Preserve the baseline and alternatives, export decision/trial audits and
  report boundary limitations independently. The policy is not a source-quality
  classifier. No ambiguous-source fallback or recursive pruning.
- Add blind-export replay and orchestration regression tests, refreshed README
  and API documentation, and release-validation instructions.

### Conditional diagnostics, frequency controls and plotting

- Screen informed network hypotheses using 0.25 pp common-network VR gain in
  addition to residual and mechanism evidence; conditionally repeat LOO for one
  leading omission pair and consider up to four third-omission alternatives.
  Add station energy concentration, normalized baseline-relative tensor distance,
  parent metadata and separate conditional outputs.
- Expose `wavelengths` and `s_velocity` in the automated workflow; `None`
  disables the distance cap. Export requested/effective bands and exclude
  unusable bands before GF preparation.
- Fix native diagnostic input-log ownership, map aspect handling and local plot
  settings, and preserve rendering traceback and final active-station metadata.

### Collective jackknife, station inventory and reserve GFs

- Extended `station_jackknife` with nested `consensus_values` (defaults:
  2/3 support, 20-degree compact groups, 40-degree strong disagreement,
  six valid omissions and 2/3 valid fraction) and opt-in `reserve_station_gf`.
  Existing calls remain supported. No automatic pruning or preferred-source
  selection is performed within the inversion.
- Export complete LOO tensors, absolute centroid parameters, common-network
  fit, group memberships, pairwise Kagan/full-tensor distances and collective
  stability diagnostics. Consensus uses only conventional active-station LOO.
- Bounded informed omission and substitution diagnostics use cached fixed-grid
  normal equations and deterministic replacement selection. When compatible
  reserve statistics are unavailable, report predicted geometry and the reason
  rather than inventing a replacement solution. No exhaustive subset search.
- Optional upfront Axitra reserve GFs preserve distinct active and reserve
  populations. Extended station-selection inventory includes preparation,
  sampling, sector/reserve ranks and GF coverage. Added `jackknife_pairwise`,
  `jackknife_summary` and `jackknife_combinations` CSV/result tables.

### Acquisition, sampling and GF reliability

- Recognize transient HTTP 502/504 and other retryable network errors, with
  bounded backoff and jitter for discovery, initialization and station downloads.
- Validate actual sampling rates against the requested band and native working
  sampling requirements, rather than excluding LH categorically. Harmonize
  incompatible integer-rate networks after response correction; handle odd
  noise-decimation ratios without modifying the original signal windows.
- Preflight waveform preparation before expensive GF generation; isolate
  failed receivers and reselect from the eligible network when possible.
- Check Axitra return status and required GF payloads, including adaptive stages;
  automatic reuse repairs an incomplete cache once or fails explicitly.
- Added offline workflow integration and numerical least-squares regression
  tests for consensus, omissions, substitutions, mixed rates, retries and cache
  recovery. The unchanged native engine and real FDSN/Axitra integration still
  require validation in the full checkout (see `VALIDATION.md`).

### Optional raw waveform QC and station selection

- Added `BayesISOLA.waveform_qc`, including the original USGS gmprocess
  ClipNet coefficients and indicators (MaxAmp, Histogram, Ping), gap detection,
  sustained active flatlines, and optional band-limited SNR diagnostics.
- `waveform_qc["ClipNet_threshold"]=0.2` exposes the original probability
  rejection cutoff as a validated user setting without changing model weights.
  The effective cutoff is included in per-candidate QC audit rows.
- `waveform_qc["ClipNet_extrapolation"]=False` skips out-of-domain neural
  network decisions instead of interpreting boundary-clamped estimates as
  calibrated classifications. `True` reproduces upstream clipping behavior.
- `channel_fallback=True` allows selection of usable alternate complete channel
  families (including different FDSN location codes); `azimuth_selection_after_qc=True`
  applies sector ranking after raw QC and optional early MouseTrap.
- Persistent `drop_stations` lists ignore absent stations; ambiguous station
  identifiers still raise informative errors.
- `run_auto_cmt(drop_stations={"before": ..., "after": ...})` adds optional
  staged manual exclusions. Early drops retain the historical behaviour and
  permit alternative stations during azimuthal selection. Late drops remove
  only the already selected stations without sector backfilling, and preserve
  the minimum-station and minimum-sector checks. The station-selection audit
  distinguishes `manual_drop` and `manual_drop_after`.
- Legacy string, list or tuple `drop_stations` arguments remain before-stage
  exclusions. Unrecognised mapping keys and invalid identifiers now fail
  before acquisition; the run record retains the staged configuration.

### Optional early native MouseTrap with cached component decisions

- Top-level `detect_mouse` remains the global enable/disable switch (default
  `True`). QC's `detect_mouse` (also default `True`) selects **upstream** native
  MouseTrap when waveform QC is enabled; setting the QC key `False` retains
  the original downstream route. No separate `mouse_stage` option.
- `mouse_s=70.0` (seconds, configurable) is the **same minimum requested
  pre-origin waveform duration in both MouseTrap modes**. Covariance-based
  waveform-window calculations may request longer records. The upstream
  coverage guard uses the same setting.
- Upstream candidate assessments reuse the original native MouseTrap fitting
  algorithm and thresholds. Decisions are cached with waveform/StationXML,
  event/station geometry and `mouse_s` hashes, then applied downstream without
  recomputing the fit. Unevaluated records are explicitly distinguished from
  clean records. Legacy downstream mode remains available for comparison.
- The native `MouseTrap.py` numerical core is unchanged. For acceleration-input
  poles-and-zeros, a temporary zero at the origin converts the synthetic
  disturbance response; the original StationXML response is unchanged.
- Added public regression coverage for feature-equivalent ClipNet inference,
  fallback selection, station exclusion lists, MouseTrap response conventions,
  cache invalidation, adjustable waveform windows and the stage-selection API.
  The focused source-level QC and staged-drop tests are not a substitute
  for a complete installed-package or full numerical inversion regression;
  these remain release gates before publishing platform wheels.

**Citation:** Kleckner, J. K., et al. (2022), *Automated Detection of Clipping
in Broadband Earthquake Records*, *Seismological Research Letters*, 93(2A),
880–896, https://doi.org/10.1785/0220210028. Adapted from USGS gmprocess;
see `BayesISOLA/data/nn_clipping/UPSTREAM.md` for licence and provenance.

## [0.3.0] - 2026-11-05

### Performance

A production auto-CMT event (all_stations + azimuth + drop_outliers_dev runs,
ML 4.1 event 2026p758320, 8 cores) went from 128.9 min to 7.9 min to all three
solutions. Results are unchanged: moment tensors agree with 0.2.2 to < 5e-8
relative (float32 rounding).

- Filtering of elementary and observed seismograms (`helpers.my_filter`) no
  longer goes through ObsPy `Trace.filter`. ObsPy resolves the filter function
  through package entry points and re-reads package metadata on every call,
  which was ~44% of all Python CPU time. The same Butterworth SOS coefficients
  are now cached and applied to all traces in one `sosfilt` call
  (bit-identical). New `helpers.filter_array`.
- Elementary seismograms are read with one `np.fromfile` instead of one
  `FortranFile.read_reals` call per sample (`fileformats.read_elemse_array`),
  and the inversion assembles G with array operations (bit-identical, the
  per-grid-point inversion is ~110x faster).
- Axitra: `gr_xyz.for` read `lastik` before assigning it, which is why the
  Fortran was built at `-O0` and points were retried up to 10 times. It is now
  initialised and the binaries are built with `-O2` (byte-identical output,
  ~2x faster); retries reduced to 2.
- Axitra runs once per source depth instead of once per grid point: every
  (grid point, station) offset of a depth is one receiver of a single
  `gr_xyz`/`elemse` run, and the output is split into the usual per-point
  elemse files (`gf_bundle_depths=True`, default). In a 1-D model this is the
  same calculation; outputs agree to float32 precision. `nrp` raised to 1000,
  `izrr` resized so memory does not grow with `nrp**2`, `elemse` allocates for
  the receivers present.
- Receiver-level Green's function store (`gf_store.py`, `gf_store_dir`):
  computed receivers are keyed by every Axitra input and reused by adaptive
  stages and by other runs of the same event (e.g. a station subset). Safe for
  concurrent writers. Adaptive stages also reuse unchanged grid points by
  coordinate.
- `decimate_shift` slices light trace copies (it deep-copied the attached
  StationXML response on every time shift), grid-boundary flags are computed
  with one grid-wide context per loop (was O(n^2)), and stations are
  downloaded in parallel (`download_workers`, default 8).

### Workflow

- `run_auto_cmt(solution_callback=...)` is called with the run mapping as soon
  as the result tables are written, before any figure or report.
- Figures and reports no longer abort a finished run: failures are collected in
  `run["plot_errors"]` and reported as warnings. Record sections and mouse
  figures are drawn after the solution (`detect_mouse(update=False)`).
- Fixed `ValueError: output array is read-only` in
  `_diagnostics.plot_adaptive_history` with pandas copy-on-write.

### Opt-in options (off by default, change results slightly)

- `gf_xl_km`: event-wide minimum Axitra `xl` so station-subset runs reuse the
  store (0.11 deg Kagan angle change on the test event).
- `gf_fmax_factor`: compute Axitra frequencies only up to a multiple of
  `freqmax` (3x: 0.5-2% change in band-passed Green's functions).
- `gf_table` (experimental, `gf_table.py`): Green's functions interpolated from
  a (depth, distance) table with exact azimuthal rotation.

## [0.2.2] - 2026-11-03

### Near-real-time waveform acquisition

- `get_mseed_stationxml` now waits until `request_end + realtime_wait_buffer_s`
  has passed. Previously the buffer was only applied when `request_end` was
  still in the future, so a run starting just after the window end could
  request data GeoNet had not yet ingested and fail for every station. The wait
  is recorded as `realtime_wait_s` in `waveform_window.csv`.
- Added retry passes for transient station download failures (HTTP 429/500/503,
  timeouts, connection drops, incomplete/corrupt miniSEED, and windows failing
  coverage validation). Up to `max_download_attempts` passes (default 3) are
  made, waiting `download_retry_wait_s` (default 60 s) between passes and
  re-requesting only the stations that failed. "No data" and empty-stream
  failures are not retried. Both options are exposed through `run_auto_cmt`.
- `download_log.csv` gains a `download_attempt` column and a `download_retry`
  status for attempts that will be retried.

## [0.2.0] - 2026-08-19

BayesISOLA 0.2.0 extends the automated workflow around the validated native
BayesISOLA point-source moment-tensor inversion. The release adds exact
workflow-level posterior products, bounded adaptive centroid searches,
station-selection and robustness diagnostics, richer reporting, and faster
Green-function/inversion orchestration while preserving the native Axitra
algorithms and moment-tensor parameterization.

### Posterior and uncertainty

- Added an exact discrete space-time posterior table over every valid final-grid
  point and source-time shift.
- Retained the numerically stable log-space posterior formulation introduced in
  0.1.1 and exposed normalized cell probabilities, posterior rank, cumulative
  probability, and 68%/95% highest-posterior-density membership.
- Added posterior diagnostics including entropy, normalized entropy, effective
  occupied cells, modal probability, and posterior probability on active
  spatial/time boundaries.
- Replaced rounded per-cell uncertainty allocation with exactly `n` categorical
  posterior-cell draws followed by conditional Gaussian moment-tensor sampling.
- Added optional preferred-cell residual-variance calibration through
  `uncertainty_scale="residual"`; `"fixed"` retains the native covariance scale.
  The residual option is a scalar empirical calibration, not structural/model
  covariance.
- Added deterministic `uncertainty_random_state` support for reproducible
  posterior sampling.
- Aligned the two physically interchangeable nodal-plane labels to the preferred
  mechanism when reporting uncertainty so arbitrary NP1/NP2 label switching does
  not inflate strike/dip/rake intervals. The sampled moment tensors themselves
  are unchanged.

### Adaptive centroid search

- Added optional bounded Axitra adaptive-grid search through
  `adaptive_grid_search`.
- Added automatic expansion when the preferred solution or sufficient posterior
  mass reaches an active spatial boundary.
- Added optional grid refinement around an interior preferred solution with
  explicit refinement limits and grid-point budgets.
- Kept waveform and Green-function time support fixed across adaptive stages so
  changing the depth search window does not silently change the likelihood.
- Added `adaptive_history`, adaptive-grid result tables, and plotting of search
  evolution.
- Improved grid construction around floating-point step boundaries and removed
  the historical single-letter horizontal-grid identifier limit.
- Fixed fixed-horizontal searches so a one-point horizontal grid is not reported
  as a horizontal boundary merely because it contains one location.

### Station acquisition and selection

- Retained the historical sequence form of `channel_priority`, for example
  `("HH", "BH", "LH")`.
- Added optional magnitude- and distance-dependent channel-family precedence
  rules through the same `channel_priority` argument, avoiding a second public
  channel-rule interface.
- Rule intervals are half-open `[min, max)` and the first matching rule wins;
  unmatched/temporarily unavailable families fall back to the configured default
  order rather than discarding the station.
- Channel families appearing only in rule mappings are automatically included in
  the FDSN metadata query.
- Added explicit `drop_stations` handling and optional azimuth-sector thinning
  with channel priority applied before distance within a sector.
- Added a complete `station_selection` audit table describing selected, manually
  dropped, and azimuth-excluded stations.

### Station robustness

- Added exact leave-one-station-out robustness diagnostics on the final converged
  full-solution grid.
- The station jackknife reports changes in Mw, depth, centroid position/time,
  Kagan angle, decomposition, condition number, variance reduction, held-out
  whitened residuals, azimuthal geometry, and grid-boundary status.
- Reworked the jackknife to retain station-wise normal-equation sufficient
  statistics while each grid point is inverted. The final leave-one-out scan
  subtracts those cached blocks instead of rereading and refiltering Green
  functions, reducing a previously expensive second pass to small matrix solves.
- The cached sufficient statistics are internal and are removed from the public
  grid after the jackknife is complete.
- Removed the jackknife progress bar because the cached calculation is now a
  short final diagnostic rather than a second long-running inversion stage.

### Green functions and inversion performance

- Added a unified `use_precalculated_Green` policy across supported Green-function
  backends: `False` forces regeneration, `"auto"` reuses compatible output and
  repairs incomplete/incompatible caches, and `True` requires a complete
  compatible cache.
- Added station-dependent and representative path-dependent Axitra 1-D models
  derived from a 3-D velocity grid while retaining the native Axitra solver.
- Added the EarthScope Syngine Green-function backend and conversion to the same
  six elementary source bases consumed by BayesISOLA's unchanged inverse
  operator.
- Added backend/model/cache metadata under `run["gf"]`.
- Reduced multiprocessing serialization by initializing invariant inversion data
  once per worker and limiting nested BLAS threading.
- Replaced an inherited repeated `todo.index(...)` result lookup with direct
  ordered result assignment, removing unnecessary quadratic Python overhead for
  large grids.
- Added optional station-wise normal-equation caching as a side-car to the native
  inversion; synthetic regression confirms cache-on/cache-off inversion results
  are unchanged for unweighted and factorized-noise covariance cases.

### Diagnostics and reporting

- Added `BayesISOLA._diagnostics` with maintained workflow-level figures for the
  CMT solution, exact posterior, adaptive-grid history, station geometry/QC,
  uncertainty, and station/component fit.
- `plot_preset="summary"` now produces the curated diagnostic suite; `"full"`
  additionally requests the native BayesISOLA plotting suite.
- Station-fit plots now preserve negative component variance reduction rather
  than clipping poor fits at 0%.
- Added `BayesISOLA._report.write_html_report()` for a curated workflow-level
  `report.html` containing posterior, uncertainty, adaptive-search, station-fit,
  jackknife, and result-table summaries.
- Kept the historical `BayesISOLA._html` renderer intact.
- `html_output=True` is independent of `plot_preset` and builds the historical
  native `index.html` using BayesISOLA's original complete native plotting
  defaults. HTML-only native figures are not displayed merely because
  `show=True`.
- Ensured adaptive covariance reconstruction retains the non-inverted covariance
  matrix when required by the native HTML covariance-matrix figure.

### Results and workflow API

- Added structured `posterior_cells`, `posterior_diagnostics`,
  `uncertainty_diagnostics`, `station_jackknife`, `adaptive_history`, and
  `station_selection` outputs.
- Added optional `save_posterior_cells` because complete posterior-cell tables can
  be large; the table remains available in memory regardless of CSV persistence.
- Added independent `html_output` (native BayesISOLA `index.html`) and
  `write_report` (curated workflow `report.html`) controls.
- Preserved the native BayesISOLA objects in the returned `run` mapping for
  direct scientific inspection and custom plotting.

### Testing and validation

- Added/updated synthetic regression coverage for exact posterior normalization,
  uncertainty allocation/reproducibility, adaptive-grid proposals, dynamic
  channel rules, azimuth controls, grid boundaries, station normal-equation
  partitioning, cached jackknife equivalence, diagnostic plotting, native HTML
  independence, and curated report generation.
- Verified cached station normal-equation collection does not alter the native
  inversion solution in unweighted or factorized-noise covariance branches.
- Retained numerical Axitra regression coverage; this release does not modify the
  validated Axitra Fortran algorithms or source basis.

### Compatibility

- Python >= 3.10
- ObsPy >= 1.5.0
- Windows and Linux
- Native BayesISOLA point-source MT parameterization and Axitra algorithms remain
  unchanged.

---

## [0.1.1] - 2026-08-16

BayesISOLA 0.1.1 is a patch release focused on numerical robustness,
cross-platform reliability, automated workflow improvements, and reporting.

### Numerical robustness

- Reworked posterior grid-point weighting to operate in log space, preventing
  overflow and underflow in the BayesISOLA posterior probability calculation.
- Added stable log-determinant handling for moment-tensor covariance matrices.
- Preserved the relative posterior probabilities while avoiding numerical
  failure for large dynamic ranges.
- Added explicit handling for cases where no finite posterior weights or valid
  inversion grid points remain.
- Improved handling of failed Green-function calculations in serial Axitra runs.
- Strengthened validation of cached Axitra Green-function files by checking the
  corresponding binary payloads.

### Moment-tensor plotting and reporting

- Improved beachball plotting robustness for full and deviatoric moment tensors.
- Removed reliance on the obsolete ObsPy `plot_zerotrace` argument.
- Normalized plotting tensors before beachball construction to improve numerical
  stability.
- Improved handling of moment tensors for which a nodal-plane representation is
  undefined.
- Fixed UTF-8 HTML output on Windows, including names and symbols containing
  non-ASCII characters.
- Fixed HTML resource-path handling when the Python environment and BayesISOLA
  output directory are located on different Windows drives.

### Automated workflow

- Added the `progress` argument to `run_auto_cmt()` so progress reporting can be
  enabled or disabled explicitly.
- Improved propagation of Green-function generation failures through the
  automated workflow.
- Added clearer errors when no valid inversion grid points remain.
- Improved recursive output-directory creation.
- Removed the possibility of silently importing an unrelated top-level
  `gf_helpers` module instead of the packaged BayesISOLA implementation.
- Added an explicit `load_data.close()` method for releasing BayesISOLA-owned
  file handles, particularly important when deleting event workspaces on
  Windows.
- `load_data.__exit__()` and object cleanup now use the explicit close method.

### Data handling

- Improved station-table loading so SEED identifiers such as station and
  location codes retain leading zeros and string values.
- Improved preservation of identifier fields when restarting workflows from
  saved station CSV files.

### Dependencies

- Raised the minimum supported ObsPy version to:

  `ObsPy >= 1.5.0`

  This avoids known FDSN error-handling issues in older ObsPy versions and
  provides improved moment-tensor plotting support.

### Testing

- Added regression tests for numerically stable posterior weighting.
- Added tests for posterior probability equivalence in well-conditioned cases.
- Added plotting and beachball robustness tests.
- Added tests for the `run_auto_cmt()` progress interface.
- Added tests for UTF-8 HTML generation and Windows-style relative resource
  paths.
- Added tests for preservation of SEED station identifiers.
- Added tests for Green-function failure and cache validation.
- Added tests for empty/invalid inversion-grid handling.
- Added tests for explicit `load_data.close()` resource cleanup.
- Extended portability and package-level regression coverage.

### Compatibility

- Python >= 3.10
- ObsPy >= 1.5.0
- Windows and Linux
- Axitra Green functions remain numerically unchanged; this release does not
  modify the validated Axitra algorithms or convergence behaviour.

---

## [0.1.0] - 2026-08-13

First standalone BayesISOLA release.

### Highlights

- Modern standalone Python package for BayesISOLA.
- Cross-platform Windows and Linux packaging.
- Bundled and validated Axitra executables.
- Automated CMT workflows through `BayesISOLA.workflows`.
- Automated waveform acquisition and Green-function generation.
- Support for full and deviatoric moment-tensor inversion.
- Noise covariance and optional cross-component covariance.
- Centroid location and time grid search.
- Automated result tables and CMT summary plots.
- Python 3.10–3.14 support.
- GitHub Actions build, numerical regression, release, and PyPI publishing.
