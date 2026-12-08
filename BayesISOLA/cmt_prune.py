"""Bounded, optional station-network selection after a BayesISOLA inversion.

Call ``auto_prune(args, options)`` after a successful, unpruned
``run_auto_cmt(*args, **options)`` with collective jackknife enabled. The
baseline exports supply all evidence; no external source mechanism, catalogue
reference angle or event-specific exclusion is needed. At most two full trials
are performed, both relative to the original network. The first acceptable
trial is preferred; otherwise the baseline remains preferred. This is a
network preference, not certification of source accuracy or location quality.

The inversion and collective candidate generation themselves are unchanged.
Import explicitly with ``from BayesISOLA.cmt_prune import auto_prune``; callers
who only need inversion and diagnostics need not import or call this module.
The 70% VR screen skips routine trials, not a source-quality assessment.
All VR values are fractions. The candidate common-network gains and held-out
errors can involve different optimized time windows; they are diagnostics,
not tests of statistical significance on identical waveform samples.
"""
from __future__ import annotations

import gc
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from BayesISOLA._jackknife_consensus import (
    FIT_IMPROVEMENT_MIN, angle, tensor_distance, tensor_ned,
)
from BayesISOLA.kagan import kagan_angle_mt

__all__ = ["auto_prune"]

# Fixed diagnostic tolerances, not reference-fitted scores. The existing
# consensus orientation threshold is read from the completed inversion.
_TENSOR_CHANGE = 0.50
_MT_COLUMNS = ["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"]


@dataclass(frozen=True)
class _Limits:
    """Internal limits inherited from the inversion and LOO configuration."""

    vr_target: float
    min_review_stations: int
    min_valid_loo: int
    min_sectors: int


def _station_ids(value):
    """Canonical, order-independent station identities from an exported cell."""
    if pd.isna(value):
        return ()
    return tuple(sorted({v.strip() for v in str(value).split(",") if v.strip()}))


def _tensor(row):
    """Convert the exported USE components to the native NED tensor."""
    return tensor_ned(row[_MT_COLUMNS].to_numpy(float))


def _similar_source(kagan, distance, max_angle):
    """Require both a similar DC orientation and a similar unit full tensor."""
    return bool(np.isfinite([kagan, distance]).all()
                and kagan <= max_angle and distance <= _TENSOR_CHANGE)


def _coherent(summary):
    """A stable orientation group with a compact full-tensor LOO ensemble."""
    spread = float(summary["median_pairwise_tensor_distance"])
    return (summary["stability_status"] == "stable"
            and np.isfinite(spread) and spread <= _TENSOR_CHANGE)


def _rank(table, columns, ascending):
    """Deterministic priority ordering; candidate ID is the final tie-break."""
    return table.sort_values(columns + ["candidate_id"],
                             ascending=ascending + [True]).iloc[0]


def choose_candidates(baseline, summary, candidates, limits, *,
                      conditional_summary=None, baseline_edge=None):
    """Shortlist at most two computed omission/substitution hypotheses.

    At the target, favour the fewest removals; below it, consider supported
    source-preserving fit improvements, then a supported conditional parent
    or alternative source. The optional second hypothesis must differ in
    source and add retained-fit evidence, or be an interior alternative to
    a newly boundary-limited target. A pair/triple is not itself evidence
    that the baseline should be replaced. All candidates refer to the
    original network, including conditional third-station combinations.

    Returns a list of (candidate row, trial type, reason) and a screen reason.
    Only the exported internal inversion quantities are used.
    """
    vr = float(baseline["variance_reduction"])
    if not np.isfinite(vr):
        return [], "Nonfinite baseline VR"
    if vr > limits.vr_target:
        return [], "Baseline VR above target"
    if summary["stability_status"] == "insufficient_evidence":
        return [], "Insufficient valid LOO evidence"
    if int(summary["n_active_stations"]) < limits.min_review_stations:
        return [], "Baseline network too small for pruning assessment"
    if candidates.empty:
        return [], "No informed candidates"

    t = candidates.loc[
        candidates.solution_computed.eq(True)
        & candidates.gf_available.eq(True)
        & candidates.analysis_type.isin(["omission", "substitution"])
        & (candidates.n_stations >= limits.min_review_stations)
        & (candidates.n_azimuth_sectors >= limits.min_sectors)
    ].copy()
    numeric = ["VR", "delta_VR_common", "tensor_distance_to_baseline",
               "kagan_to_baseline_deg", "condition_number", "azimuthal_gap_deg"]
    t = t.loc[np.isfinite(t[numeric].to_numpy(float)).all(axis=1)].copy()
    t["omitted_stations"] = t.omitted_stations.map(lambda x: ",".join(_station_ids(x)))
    t["replacement_stations"] = t.replacement_stations.map(lambda x: ",".join(_station_ids(x)))
    t["n_omitted"] = t.omitted_stations.map(lambda x: len(_station_ids(x)))
    t["n_added"] = t.replacement_stations.map(lambda x: len(_station_ids(x)))
    t = t.loc[t.n_omitted.between(1, 3)].copy()
    max_angle = float(summary["max_kagan_deg"])
    t["similar"] = ((t.kagan_to_baseline_deg <= max_angle)
                    & (t.tensor_distance_to_baseline <= _TENSOR_CHANGE))
    fit_evidence = ((t.delta_VR_common >= FIT_IMPROVEMENT_MIN)
                    | (t.analysis_reason.str.contains("residual_outlier", na=False)
                       & (t.delta_VR_common >= 0)))
    t = t.loc[fit_evidence & (~t.similar | (t.VR > vr))].copy()
    # Do not test duplicate representations of the same actual network.
    t = t.sort_values("candidate_id").drop_duplicates(
        ["omitted_stations", "replacement_stations"], keep="first")
    if t.empty:
        return [], "No eligible computed networks"

    # A replacement must offer more than a negligible raw-VR increase when
    # it provides no azimuthal improvement and no better retained fit.
    redundant = []
    for i, r in t.loc[t.analysis_type.eq("substitution")].iterrows():
        o = t.loc[t.analysis_type.eq("omission")
                  & t.omitted_stations.eq(r.omitted_stations)]
        if o.empty:
            continue
        o = o.iloc[0]
        no_geometry = (r.n_azimuth_sectors <= o.n_azimuth_sectors
                       and r.azimuthal_gap_deg >= o.azimuthal_gap_deg - 1e-6)
        if (no_geometry and r.VR < o.VR + FIT_IMPROVEMENT_MIN
                and r.delta_VR_common <= o.delta_VR_common + 1e-10
                and not (r.VR >= limits.vr_target > o.VR)):
            redundant.append(i)
    t = t.drop(index=redundant)
    if t.empty:
        return [], "No distinct eligible networks"

    def hypothesis(r, reason):
        return r, "fit" if r.similar else "mechanism", reason

    def distinct(table, primary):
        a = _tensor(primary)
        keep = []
        for _, q in table.iterrows():
            b = _tensor(q)
            ka, td = angle(a, b, kagan_angle_mt), tensor_distance(a, b)
            keep.append(np.isfinite([ka, td]).all()
                        and not _similar_source(ka, td, max_angle))
        return table.loc[np.asarray(keep, dtype=bool)]

    target = t.loc[t.VR >= limits.vr_target]
    if not target.empty:
        r = _rank(target, ["n_omitted", "on_grid_edge", "delta_VR_common", "n_added", "VR"],
                  [True, True, False, True, False])
        out = [hypothesis(r, "Smallest eligible network reaching VR target")]
        if (baseline_edge is not None and bool(r.on_grid_edge)
                and not bool(baseline_edge["centroid_on_active_spatial_boundary"])):
            interior = distinct(t.loc[~t.on_grid_edge.eq(True) & ~t.similar], r)
            if not interior.empty:
                q = _rank(interior, ["n_omitted", "delta_VR_common", "VR", "n_added"],
                          [True, False, False, True])
                out.append(hypothesis(q, "Interior alternative to boundary-limited target"))
        return out, "Target candidate"

    fit = t.loc[t.similar].copy()
    # Below target, extra omissions must offer both better overall fit and
    # better retained fit than a smaller source-preserving network.
    if not fit.empty:
        keep = []
        for _, r in fit.iterrows():
            simpler = fit.loc[fit.n_omitted < r.n_omitted]
            keep.append(not ((simpler.VR >= r.VR - FIT_IMPROVEMENT_MIN)
                             | (simpler.delta_VR_common >= r.delta_VR_common)).any())
        fit = fit.loc[keep]
    changed = t.loc[~t.similar]
    parent = None
    if conditional_summary is not None and _coherent(conditional_summary):
        label = ",".join(_station_ids(conditional_summary["parent_omitted_stations"]))
        p = changed.loc[changed.analysis_type.eq("omission")
                        & changed.omitted_stations.eq(label)]
        if not p.empty:
            parent = p.iloc[0]

    if _coherent(summary) and not fit.empty:
        r = _rank(fit, ["VR", "n_omitted", "delta_VR_common", "n_added"],
                  [False, True, False, True])
        reason = "Supported source-preserving fit improvement"
        if parent is not None and parent.VR > r.VR and parent.delta_VR_common > r.delta_VR_common:
            r, reason = parent, "Changed source supported by conditional jackknife"
    elif parent is not None:
        r, reason = parent, "Changed source supported by conditional jackknife"
    elif not changed.empty:
        r = _rank(changed, ["VR", "delta_VR_common", "n_omitted", "n_added"],
                  [False, False, True, True])
        reason = "Leading changed-source waveform fit"
    else:
        r = _rank(fit, ["VR", "n_omitted", "delta_VR_common", "n_added"],
                  [False, True, False, True])
        reason = "Source-preserving fit improvement"
    out = [hypothesis(r, reason)]

    alt = changed.loc[changed.candidate_id.ne(r.candidate_id)
                      & (changed.delta_VR_common >= r.delta_VR_common + FIT_IMPROVEMENT_MIN)]
    if parent is not None and r.candidate_id == parent.candidate_id:
        # Prefer the independently assessed conditional pair to an unchecked
        # third removal unless the pair itself fails the full assessment.
        alt = alt.loc[alt.n_omitted <= r.n_omitted]
    alt = distinct(alt, r)
    if not alt.empty:
        q = _rank(alt, ["delta_VR_common", "n_omitted", "VR", "n_added"],
                  [False, True, False, True])
        out.append(hypothesis(q, "Distinct retained-network fit alternative"))
    return out, "Below target"


def _component_table(table, common):
    """Identify actual used components and weights, preserving location codes."""
    t = table.loc[table.used.eq(True)].copy()
    loc = t.location.fillna("--").astype(str).replace("", "--")
    t["station_id"] = t.network.astype(str) + "." + t.station.astype(str) + "." + loc
    return t.loc[t.station_id.isin(common)].set_index(["station_id", "component"]).sort_index()


def compare_processing(original, actual, candidate, limits, *,
                       original_components, actual_components):
    """Check the actual receiver set and processing of common observations.

    Native working sampling can change with the selected receiver set. Record
    that separately, require every active band below Nyquist, and subsequently
    require reproduction of the cached tensor if the working rate changes.
    Used component identities and their weights are checked, not just counts.
    """
    a = original.loc[original.active_in_inversion.eq(True)].set_index("station_id")
    b = actual.loc[actual.active_in_inversion.eq(True)].set_index("station_id")
    original_ids, actual_ids = set(a.index), set(b.index)
    omitted = set(_station_ids(candidate["omitted_stations"]))
    added = set(_station_ids(candidate["replacement_stations"]))
    common = sorted(original_ids & actual_ids)
    unique = a.index.is_unique and b.index.is_unique
    network_matches = (unique and omitted <= original_ids and not (added & original_ids)
                       and actual_ids == ((original_ids - omitted) | added)
                       and len(actual_ids) == int(candidate["n_stations"])
                       and b.azimuth_sector.nunique() >= limits.min_sectors)

    processing_matches = sampling_matches = noise_sampling_matches = False
    if unique and common:
        cols = ["usable_components", "effective_fmin_hz", "effective_fmax_hz",
                "processing_sampling_rate_hz"]
        c0, c1 = _component_table(original_components, common), _component_table(actual_components, common)
        component_cols = ["weight", "fmin_hz", "fmax_hz"]
        component_matches = (c0.index.is_unique and c1.index.is_unique
                             and c0.index.equals(c1.index)
                             and set(c0.index.get_level_values(0)) == set(common)
                             and np.allclose(c0[component_cols].to_numpy(float),
                                             c1[component_cols].to_numpy(float), rtol=1e-8, atol=1e-10))
        processing_matches = (component_matches
                              and np.allclose(a.loc[common, cols].to_numpy(float),
                                              b.loc[common, cols].to_numpy(float), rtol=1e-8, atol=1e-10)
                              and a.loc[common, "selected_channels"].equals(b.loc[common, "selected_channels"]))
        sampling_matches = np.allclose(a.loc[common, "working_sampling_rate_hz"],
                                      b.loc[common, "working_sampling_rate_hz"], rtol=1e-8, atol=1e-10)
        if "noise_preparation_rate_hz" in a and "noise_preparation_rate_hz" in b:
            noise_sampling_matches = np.allclose(a.loc[common, "noise_preparation_rate_hz"],
                                                b.loc[common, "noise_preparation_rate_hz"],
                                                rtol=1e-8, atol=1e-10, equal_nan=True)
    fmin = b.effective_fmin_hz.to_numpy(float)
    fmax = b.effective_fmax_hz.to_numpy(float)
    sr = b.working_sampling_rate_hz.to_numpy(float)
    sampling_compatible = bool(len(b) and np.isfinite([fmin, fmax, sr]).all()
                               and np.all((fmin > 0) & (fmax > fmin) & (sr > 2 * fmax)))
    return dict(network_matches=bool(network_matches), processing_matches=bool(processing_matches),
                sampling_matches=bool(sampling_matches), sampling_compatible=sampling_compatible,
                noise_sampling_matches=bool(noise_sampling_matches), n_common_stations=len(common),
                actual_n_stations=len(actual_ids), actual_removed=",".join(sorted(original_ids - actual_ids)),
                actual_added=",".join(sorted(actual_ids - original_ids)))


def heldout_comparison(baseline_loo, trial_loo, checks, limits, min_valid_frac):
    """Compare paired LOO prediction errors on the same retained stations.

    The statistic is the whitened mean squared residual per waveform value,
    with one value per station. Require matching component/filter/working and
    noise preparation sampling, finite positive errors, and matching numbers
    of held-out values (recovered as sum of squares / mean square). Report the
    ratio of station-mean MSEs and the median of station-wise MSE ratios. Both
    exceeding one indicate consistent deterioration, rather than a single
    noisy observation or a higher training VR. Use the existing valid-LOO
    count/fraction, not an additional fitted threshold.

    Noise covariance and preferred absolute-time windows are independently
    estimated; equal metadata/counts do not prove identical covariance or
    waveform samples. This is a conservative comparative prediction check,
    not a formal paired likelihood test. If rates/counts do not permit a
    comparison, report unavailable; do not fabricate a deterioration.
    """
    result = dict(heldout_status="unavailable", heldout_n_paired=0,
                  heldout_mean_mse_ratio=np.nan, heldout_median_mse_ratio=np.nan,
                  heldout_deteriorated=False)
    if not all(checks[k] for k in ("network_matches", "processing_matches",
                                   "sampling_matches", "noise_sampling_matches")):
        result["heldout_status"] = "processing_or_sampling_differs"
        return result
    a, b = (t.set_index("station_id") for t in (baseline_loo, trial_loo))
    if not a.index.is_unique or not b.index.is_unique:
        result["heldout_status"] = "duplicate_station_ids"
        return result
    common = sorted(set(a.index) & set(b.index))
    a, b = a.loc[common], b.loc[common]
    m0, m1 = (t.heldout_mean_squared_whitened_residual.to_numpy(float) for t in (a, b))
    q0, q1 = (t.heldout_whitened_misfit.to_numpy(float) for t in (a, b))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        n0, n1 = q0 / m0, q1 / m1
        ratio = m1 / m0
    valid = (np.isfinite([m0, m1, q0, q1, n0, n1, ratio]).all(axis=0)
             & (m0 > 0) & (m1 > 0) & (n0 > 0) & (n1 > 0)
             & np.isclose(n0, n1, rtol=0, atol=1e-5)
             & np.isclose(n0, np.rint(n0), rtol=0, atol=1e-5)
             & np.isclose(n1, np.rint(n1), rtol=0, atol=1e-5)
             & (a.n_components.to_numpy() == b.n_components.to_numpy()))
    n = int(valid.sum())
    result["heldout_n_paired"] = n
    if (n < limits.min_valid_loo or n / max(checks["n_common_stations"], 1) < min_valid_frac
            or len(common) != checks["n_common_stations"]):
        result["heldout_status"] = "insufficient_matched_loo"
        return result
    mean_ratio = float(m1[valid].mean() / m0[valid].mean())
    median_ratio = float(np.median(ratio[valid]))
    if not np.isfinite([mean_ratio, median_ratio]).all():
        return result
    # Only a consistent increase in both summaries vetoes a changed source.
    # The tiny tolerance is floating-point hygiene, not a fit threshold.
    worse = mean_ratio > 1 + 1e-10 and median_ratio > 1 + 1e-10
    result.update(heldout_status="compared", heldout_mean_mse_ratio=mean_ratio,
                  heldout_median_mse_ratio=median_ratio, heldout_deteriorated=bool(worse))
    return result


def assess_trial(baseline, summary, baseline_edge, solution, trial_summary,
                 trial_edge, candidate, limits, *, checks, heldout):
    """Decide whether a complete trial is preferable to the original baseline.

    Require the intended network, comparable processing and a valid compact
    trial consensus. Accept a source-preserving fit improvement; for a
    changed source require improved internal support or a supported target
    fit. An already coherent baseline is protected against unsupported
    changes. A different source is not accepted if common-station held-out
    errors consistently increase. No fallback adopts an ambiguous trial.
    Boundary status is reported independently of this provisional preference.
    """
    a, b, c = (_tensor(row) for row in (baseline, solution, candidate))
    kagan, distance = angle(a, b, kagan_angle_mt), tensor_distance(a, b)
    predicted_kagan = angle(c, b, kagan_angle_mt)
    predicted_distance = tensor_distance(c, b)
    max_angle = float(summary["max_kagan_deg"])
    same = _similar_source(kagan, distance, max_angle)
    edge = bool(trial_edge["centroid_on_active_spatial_boundary"])
    new_edge = edge and not bool(baseline_edge["centroid_on_active_spatial_boundary"])
    group = float(trial_summary["largest_group_fraction"])
    spread = float(trial_summary["median_pairwise_tensor_distance"])
    old_group = float(summary["largest_group_fraction"])
    old_spread = float(summary["median_pairwise_tensor_distance"])
    vr, old_vr = float(solution["variance_reduction"]), float(baseline["variance_reduction"])
    n_valid = int(trial_summary["n_valid_loo"])
    n_active = int(trial_summary["n_active_stations"])
    enough = (n_active == checks["actual_n_stations"]
              and n_active >= limits.min_review_stations
              and n_active >= n_valid >= max(limits.min_valid_loo, int(trial_summary["min_valid_loo"]))
              and n_valid / n_active >= float(trial_summary["min_valid_frac"]))
    result = dict(adopt=False, eligible_for_preference=False,
                  actual_trial_type="fit" if same else "mechanism",
                  rerun_kagan_to_baseline=kagan, rerun_tensor_change=distance,
                  prediction_kagan=predicted_kagan, prediction_tensor_distance=predicted_distance,
                  trial_VR=vr, trial_stability=trial_summary["stability_status"],
                  trial_consensus=trial_summary["consensus_fraction"],
                  trial_group_fraction=group, trial_tensor_spread=spread,
                  trial_boundary=edge, new_spatial_boundary=new_edge,
                  trial_n_stations=n_active, trial_n_valid_loo=n_valid,
                  trial_location_status="boundary_limited" if edge else "interior")

    if not all(checks[k] for k in ("network_matches", "processing_matches", "sampling_compatible")):
        reason = "Network, retained processing or sampling compatibility differs"
    elif not checks["sampling_matches"] and not _similar_source(predicted_kagan, predicted_distance, max_angle):
        reason = "Working sampling changed and cached source was not reproduced"
    elif not enough or not np.isfinite([vr, old_vr, kagan, distance, group, spread]).all():
        reason = "Insufficient valid LOO or nonfinite source diagnostics"
    else:
        result["eligible_for_preference"] = True
        more_supported = (np.isfinite([old_group, old_spread]).all()
                          and group >= old_group and spread <= old_spread
                          and (group > old_group or spread < old_spread))
        improves_vr = vr > old_vr
        target_supported = (improves_vr and vr >= limits.vr_target
                            and np.isfinite(old_spread) and spread <= old_spread
                            and float(candidate["delta_VR_common"]) >= FIT_IMPROVEMENT_MIN)
        if not _coherent(trial_summary):
            reason = "Trial lacks compact mechanism consensus; retain baseline"
        elif not same and heldout["heldout_deteriorated"]:
            reason = "Changed source worsens both common-station held-out error summaries"
        elif same and improves_vr:
            result["adopt"] = True
            reason = "Improved VR with retained source and compact consensus"
        elif not same and target_supported:
            result["adopt"] = True
            reason = "Changed source reaches VR target with compact consensus and reduced tensor spread"
        elif not same and (more_supported if _coherent(summary) else
                           (improves_vr or more_supported or summary["stability_status"] != "stable")):
            result["adopt"] = True
            reason = "Changed source provisionally preferred by fit and internal support"
        else:
            reason = "Insufficient evidence to prefer trial; retain unresolved alternative"
    if edge:
        reason += "; centroid boundary limited"
    if not checks["sampling_matches"]:
        reason += "; network-dependent working sampling changed"
    if not same and heldout["heldout_status"] != "compared":
        reason += "; comparable held-out errors unavailable"
    result["outcome_reason"] = reason
    return result


def _read_components(directory):
    """Read component metadata without losing zero-padded location codes."""
    return pd.read_csv(directory / "results" / "station_df.csv",
                       dtype={"network": str, "station": str, "location": str})


def _read_row(directory, filename):
    """Read a required single-row diagnostic, rejecting ambiguous summaries."""
    table = pd.read_csv(directory / "results" / filename)
    if len(table) != 1:
        raise ValueError(f"Expected one summary row in {directory / 'results' / filename}")
    return table.iloc[0]


def _write_csv(table, path):
    """Replace an audit file only after the complete new table is written."""
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)


def auto_prune(args, options, *, vr_target=0.70):
    """Execute the bounded downstream pruning policy after a baseline inversion.

    Parameters
    ----------
    args : sequence
        The six positional arguments of the completed ``run_auto_cmt`` call.
    options : mapping
        The original, unchanged inversion keyword arguments. The baseline
        must have no manual exclusions and must export collective diagnostics.
        For a downloaded baseline, trials use its acquired station/file table;
        for a local baseline they use the original local input table. They
        share the configured GF store where compatible. Keep original input
        waveforms and metadata available until the trials complete.
    vr_target : float, default 0.70
        Fractional VR above which routine pruning is skipped. At or below the
        target, computed alternatives can be investigated. This is a practical
        screening target, not a source-quality boundary.

    Returns
    -------
    decision : dict
        Baseline and preferred solution metadata, including relative directory,
        fractional VR, support and location limitations. A selected trial is
        provisional, not an independently validated mechanism.
    trials : pandas.DataFrame
        All executed trial decisions and comparison diagnostics.
    trial_work : list
        ``(trial_options, lightweight_run_metadata)`` for caller-managed cleanup.
        No large native inversion objects are retained by this function.

    Notes
    -----
    The station and valid-LOO minima are inherited from ``options``. For the
    tested configuration, use four retained stations, five valid LOO solutions,
    the existing two-thirds fractions and reserve station GFs. A network
    needs at least five active stations in this configuration to be reviewed.
    Reserve GFs permit substitution candidates; without them, only actually
    computed candidates with available GFs are eligible.

    The held-out check is a veto for changed sources only when the mean and
    median paired error summaries both increase. If comparable errors are
    unavailable, the other acceptance conditions still apply and the audit
    records this limitation. Neither compact consensus nor high VR establishes
    absolute source accuracy.

    Writes ``pruning_trials.csv`` and ``pruning_decision.csv`` in the baseline
    directory. Candidate directories remain separate. There is no automatic
    data deletion, recursive pruning, external CMT lookup or ranking of
    multiple accepted trials. Native inversion failures propagate to the
    caller; completed trial audits and work directories are retained.
    """
    # Import the actual wrapper lazily so pure selection/assessment helpers
    # can be independently replayed against exported numerical results.
    from BayesISOLA.workflows import (
        run_auto_cmt, _normalize_azimuth_control, _normalize_station_jackknife,
        _split_station_drops,
    )

    if len(args) != 6:
        raise ValueError("Expected the six original run_auto_cmt positional arguments.")
    if not np.isfinite(vr_target) or not 0 < vr_target <= 1:
        raise ValueError("vr_target must be a fractional VR in (0, 1].")
    if any(_split_station_drops(options.get("drop_stations"))):
        raise ValueError("auto_prune requires an unpruned baseline, not a prior trial.")
    jk = _normalize_station_jackknife(options.get("station_jackknife"))
    az = _normalize_azimuth_control(options.get("azimuth_control"))
    if not jk["enabled"]:
        raise ValueError("Enable station_jackknife in the baseline inversion.")
    cv = jk["consensus_values"]
    minimum = max(jk["jackknife_min_stations"], az["minimum_stations"] if az["azimuth_selection"] else 1)
    limits = _Limits(float(vr_target), max(minimum + 1, cv["min_valid_loo"]),
                     cv["min_valid_loo"], az["azimuth_min_sectors"] if az["azimuth_selection"] else 1)

    evid = str(args[0])
    directory = Path(options["output_dir"]).expanduser().resolve()
    event = pd.read_csv(directory / "metadata" / "event.csv").iloc[0]
    if (str(event["event_id"]) != evid
            or pd.Timestamp(event["origin_time"]) != pd.Timestamp(str(args[1]))
            or not np.allclose(event[["event_lon", "event_lat", "event_depth_km", "magnitude"]].to_numpy(float),
                               np.asarray(args[2:], float), rtol=1e-10, atol=1e-8)):
        raise ValueError("Baseline event metadata do not match the original CMT arguments.")
    baseline = _read_row(directory, "solution_summary.csv")
    summary = _read_row(directory, "jackknife_summary.csv")
    edge = _read_row(directory, "grid_edge_diagnostic.csv")
    for name, value in cv.items():
        if not np.isclose(float(summary[name]), float(value)):
            raise ValueError(f"Baseline consensus setting {name} differs from options.")
    candidates = pd.read_csv(directory / "results" / "jackknife_combinations.csv")
    conditional = (_read_row(directory, "conditional_jackknife_summary.csv")
                   if summary.get("conditional_status") == "evaluated" else None)
    hypotheses, reason = choose_candidates(baseline, summary, candidates, limits,
                                           conditional_summary=conditional, baseline_edge=edge)
    vr = float(baseline["variance_reduction"])
    boundary = bool(edge["centroid_on_active_spatial_boundary"])
    record = dict(evid=evid, status="pruning_in_progress", baseline_VR=vr,
                  baseline_stability=summary["stability_status"], baseline_consensus=summary["consensus_fraction"],
                  baseline_tensor_spread=summary["median_pairwise_tensor_distance"], baseline_boundary=boundary,
                  baseline_n_stations=int(summary["n_active_stations"]), selection_reason=reason,
                  shortlisted_candidates=",".join(str(c.candidate_id) for c, _, _ in hypotheses),
                  selected_solution="baseline", selected_directory=".", selected_candidate_id="",
                  selected_VR=vr, selected_stability=summary["stability_status"],
                  selected_consensus=summary["consensus_fraction"],
                  selected_tensor_spread=summary["median_pairwise_tensor_distance"],
                  selected_n_stations=int(summary["n_active_stations"]),
                  selected_location_status="boundary_limited" if boundary else "interior",
                  drop_before="", drop_after="", actual_removed="", actual_added="",
                  outcome="skip", outcome_reason=reason)
    trials, trial_work = [], []
    trials_path = directory / "pruning_trials.csv"
    _write_csv(pd.DataFrame([record]), directory / "pruning_decision.csv")
    _write_csv(pd.DataFrame(columns=["evid", "candidate_id", "trial_directory", "adopt", "status"]), trials_path)
    print(f"Baseline VR: {100 * vr:.2f}% | {summary['stability_status']} | {reason}")

    if hypotheses:
        original = pd.read_csv(directory / "metadata" / "station_selection.csv")
        components = _read_components(directory)
        baseline_loo = pd.read_csv(directory / "results" / "station_jackknife.csv")
        active_ids = set(original.loc[original.active_in_inversion.eq(True), "station_id"])
        if (len(active_ids) != int(summary["n_active_stations"])
                or not baseline_loo.station_id.is_unique
                or set(baseline_loo.station_id) != active_ids):
            raise ValueError("Baseline active station inventory differs from jackknife exports.")
        if str(options.get("waveform_source", "fdsn")).lower().strip() == "local":
            inventory = options.get("station_df")
            if inventory is None:
                raise ValueError("Original local station_df is required.")
        else:
            inventory = directory / "metadata" / "stations_downloaded.csv"
            if not inventory.is_file():
                raise FileNotFoundError(f"Original acquired waveform inventory missing: {inventory}")

        for order, (candidate, trial_type, why) in enumerate(hypotheses, 1):
            cid = str(candidate.candidate_id)
            if not re.fullmatch(r"C[0-9]+", cid):
                raise ValueError(f"Unexpected candidate identifier: {cid!r}")
            omitted = _station_ids(candidate.omitted_stations)
            added = _station_ids(candidate.replacement_stations)
            drops = ({"before": omitted, "after": None} if candidate.analysis_type == "substitution"
                     else {"before": None, "after": omitted})
            trial_dir = directory / f"candidate_{cid}"
            if trial_dir.is_symlink():
                raise ValueError(f"Refusing symlinked trial directory: {trial_dir}")
            trial_options = dict(options, output_dir=trial_dir, waveform_source="local",
                                 station_df=inventory, drop_stations=drops)
            tr = dict(evid=evid, trial_order=order, candidate_id=cid, trial_directory=trial_dir.name,
                      trial_type=trial_type, trial_selection_reason=why,
                      drop_before=",".join(drops["before"] or ()), drop_after=",".join(drops["after"] or ()),
                      expected_added=",".join(added), n_omitted=len(omitted), n_added=len(added),
                      predicted_VR=float(candidate.VR), predicted_common_gain=float(candidate.delta_VR_common),
                      predicted_tensor_change=float(candidate.tensor_distance_to_baseline))
            print(f"Trial {order}: {cid} | {drops} | expected added {added} | predicted VR {100*candidate.VR:.2f}%")
            try:
                run = run_auto_cmt(*args, **trial_options)
                work = dict(inputs=SimpleNamespace(outdir=run["inputs"].outdir),
                            gf={k: run["gf"].get(k) for k in ("source", "path")},
                            result_paths=dict(run["result_paths"]))
                trial_work.append((trial_options, work))
                del run
                gc.collect()
                actual = pd.read_csv(trial_dir / "metadata" / "station_selection.csv")
                solution = _read_row(trial_dir, "solution_summary.csv")
                trial_summary = _read_row(trial_dir, "jackknife_summary.csv")
                trial_edge = _read_row(trial_dir, "grid_edge_diagnostic.csv")
                trial_loo = pd.read_csv(trial_dir / "results" / "station_jackknife.csv")
                trial_active_ids = set(actual.loc[actual.active_in_inversion.eq(True), "station_id"])
                if not trial_loo.station_id.is_unique or set(trial_loo.station_id) != trial_active_ids:
                    raise ValueError("Trial active station inventory differs from jackknife exports.")
                checks = compare_processing(original, actual, candidate, limits,
                                            original_components=components, actual_components=_read_components(trial_dir))
                heldout = heldout_comparison(baseline_loo, trial_loo, checks, limits, float(cv["min_valid_frac"]))
                assessment = assess_trial(baseline, summary, edge, solution, trial_summary,
                                          trial_edge, candidate, limits, checks=checks, heldout=heldout)
                tr.update(checks, **heldout, **assessment, status="complete")
            except Exception as exc:
                tr.update(status="failed", adopt=False, outcome_reason=str(exc))
                trials.append(tr)
                _write_csv(pd.DataFrame(trials), trials_path)
                raise
            trials.append(tr)
            _write_csv(pd.DataFrame(trials), trials_path)
            print(f"Trial VR: {100*tr['trial_VR']:.2f}% | {tr['outcome_reason']}")
            if tr["adopt"]:
                record.update(selected_solution="candidate", selected_directory=trial_dir.name,
                              selected_candidate_id=cid, selected_VR=tr["trial_VR"],
                              selected_stability=tr["trial_stability"], selected_consensus=tr["trial_consensus"],
                              selected_tensor_spread=tr["trial_tensor_spread"], selected_n_stations=tr["trial_n_stations"],
                              selected_location_status=tr["trial_location_status"],
                              drop_before=tr["drop_before"], drop_after=tr["drop_after"],
                              actual_removed=tr["actual_removed"], actual_added=tr["actual_added"],
                              outcome="adopt", outcome_reason=tr["outcome_reason"])
                break  # First acceptable trial. Never rank accepted trials or prune recursively.
        else:
            record.update(outcome="retain_baseline_with_alternative",
                          outcome_reason="No acceptable trial; retain baseline and archived alternatives")

    record.update(status="pruning_complete", n_trials=len(trials), trial_directories=",".join(t["trial_directory"] for t in trials))
    table = pd.DataFrame(trials) if trials else pd.DataFrame(
        columns=["evid", "candidate_id", "trial_directory", "adopt", "status"])
    table["selected"] = table.trial_directory.eq(record["selected_directory"])
    _write_csv(table, trials_path)
    _write_csv(pd.DataFrame([record]), directory / "pruning_decision.csv")
    return record, table, trial_work
