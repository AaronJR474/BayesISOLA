"""Waveform quality control for BayesISOLA (initial stage: ClipNet).

Clipping implementation adapted from USGS gmprocess's ``clipping`` modules,
including the original five-input neural-network parameters. Does not import
or depend on gmprocess or statsmodels and does not modify the input waveforms.

References
----------
Kleckner, J. K., Withers, K., Thompson, E. M., Rekoske, J. M., Wolin, E.,
& Moschetti, M. P. (2022). Automated Detection of Clipping in Broadband
Earthquake Records. Seismological Research Letters, 93(2A), 880-896.
https://doi.org/10.1785/0220210028

USGS gmprocess: https://code.usgs.gov/ghsc/esi/groundmotion-processing
Upstream clipping code and NN weights: public domain/CC0 1.0 (see the
included ``data/nn_clipping/UPSTREAM.md``). Changes: standalone NumPy
inference, NumPy-only fixed-alpha histogram smoothing, ObsPy Stream/Trace
support without gmprocess types, and explicit, non-mutating results.

The ClipNet model was developed for broadband earthquake records; current
USGS gmprocess also applies its check to strong-motion instruments. Its
per-instrument performance still warrants external validation. Input must be
*raw digitizer counts*, not response-corrected physical units.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

_MODEL_DIR = Path(__file__).resolve().parent / "data" / "nn_clipping"
_MODEL_LOWER = np.array([4.0, 0.68681514, 0.0, 0.0, 0.0])
_MODEL_UPPER = np.array([8.8, 445.8965938, 1.0, 1.0, 1.0])


@lru_cache(maxsize=1)
def _clipnet_weights():
    """Read the exact, bundled Kleckner/gmprocess NN coefficients once."""
    w1 = np.loadtxt(_MODEL_DIR / "weight_1.csv", delimiter=",")
    b1 = np.loadtxt(_MODEL_DIR / "bias_1.csv", delimiter=",").reshape(1, -1)
    wout = np.loadtxt(_MODEL_DIR / "weight_output.csv", delimiter=",").reshape(-1, 1)
    bout = float(np.loadtxt(_MODEL_DIR / "bias_output.csv", delimiter=","))
    if w1.shape != (5, 16) or b1.shape != (1, 16) or wout.shape != (16, 1):
        raise ValueError("Unexpected bundled ClipNet weight dimensions.")
    return w1, b1, wout, bout


def clipnet_probability(magnitude, distance_km, max_amp=False, histogram=False, ping=False):
    """Evaluate the *original* gmprocess ClipNet, given its three binary features.

    Parameters
    ----------
    magnitude, distance_km : float
        Event magnitude and epicentral distance in km. As in gmprocess, these
        are limited to [4, 8.8] and [0, 445] before inference.
    max_amp, histogram, ping : bool
        Results of the three upstream clipping heuristics.

    Returns
    -------
    float
        Estimated clipping probability in [0, 1]. The model is not calibrated
        beyond its training range; use with caution outside that range.
    """
    magnitude, distance_km = float(magnitude), float(distance_km)
    if not np.isfinite([magnitude, distance_km]).all() or distance_km < 0:
        raise ValueError("magnitude and nonnegative distance_km must be finite.")
    x = np.array([
        np.clip(magnitude, 4.0, 8.8), np.clip(distance_km, 0.0, 445.0),
        float(bool(max_amp)), float(bool(histogram)), float(bool(ping)),
    ])
    # Preserve gmprocess clipping_ann.py's published input transform exactly.
    x = 2.0 * x / (_MODEL_UPPER - _MODEL_LOWER)
    w1, b1, wout, bout = _clipnet_weights()
    h = np.maximum(0.0, x @ w1 + b1[0])
    score = float(h @ wout[:, 0] + bout)
    return float(1.0 / (1.0 + np.exp(-score)))


def _trim_tail(values):
    """Exact gmprocess ClipDetection._trim_trace() tail selection."""
    a = np.asarray(values, dtype=float)
    max_abs = np.max(np.abs(a))
    under = np.flatnonzero(np.abs(a) < (0.05 * max_abs))
    end = len(a)
    for idx, diff in zip(under[::-1], np.diff(under)[::-1]):
        if diff > 1:
            end = int(idx)
            break
    return a[:end]


def _ses_fitted(values, alpha):
    """Simple exponential smoothing, using least-squares initial level.

    Replaces statsmodels' fixed-alpha ``ExponentialSmoothing(...).fit(...)``
    without requiring statsmodels at runtime. The optimized initial level has
    an analytical least-squares solution for a fixed smoothing coefficient.
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n == 0:
        return y.copy()
    # yhat[t] = (1-alpha)^t * initial + baseline[t]. Coefficients for
    # initial level decay rapidly, so the numerator/denominator can be
    # accumulated while computing the baseline solution.
    base = np.empty(n, dtype=float)
    base[0] = 0.0
    for t in range(1, n):
        base[t] = alpha * y[t - 1] + (1 - alpha) * base[t - 1]
    k = (1 - alpha) ** np.arange(n)
    initial = float(np.dot(k, y - base) / np.dot(k, k))
    fitted = base + k * initial
    return fitted


def _find_peaks(signal, threshold):
    """Largest local maxima matching the gmprocess histogram heuristic."""
    peaks = []
    for idx in range(1, len(signal) - 1):
        if signal[idx] >= threshold and signal[idx] > signal[idx - 1] and signal[idx] > signal[idx + 1]:
            peaks.append((float(signal[idx]), idx))
    peaks.sort(key=lambda item: item[0], reverse=True)
    return peaks[:100]


def _clip_interval(signal, peaks, threshold):
    """Look for an extended flat extremum, following gmprocess Histogram."""
    for _, peak in peaks:
        avg = abs(signal[peak])
        start = peak
        left = peak - 1
        count = 1
        while left >= 1:
            count += 1
            value = abs(signal[left])
            previous = abs(signal[left + 1])
            avg = ((count - 1) * avg + value) / count
            if abs(avg - value) > threshold or abs(value - previous) > threshold:
                start = left + 1
                break
            left -= 1

        avg = abs(signal[peak])
        stop = peak
        right = peak + 1
        count = 1
        while right < len(signal):
            count += 1
            value = abs(signal[right])
            previous = abs(signal[right - 1])
            avg = ((count - 1) * avg + value) / count
            if abs(avg - value) > threshold or abs(value - previous) > threshold:
                stop = right - 1
                break
            right += 1
        if start != stop:
            return start, stop
    return None


def _histogram_feature(values, num_bins=6200, search_width_bins=700, min_width=7):
    """gmprocess Histogram feature with NumPy-only smoothing."""
    counts, edges = np.histogram(values, bins=num_bins)
    smooth1 = _ses_fitted(counts.astype(float), 0.2)
    amp_hist = _ses_fitted(smooth1[::-1], 0.2)[::-1]
    smooth2 = _ses_fitted(amp_hist, 0.025)
    smooth_hist = _ses_fitted(smooth2[::-1], 0.025)[::-1]
    novelty = amp_hist - smooth_hist

    # Find the first sufficiently wide positive novelty bump near each edge.
    negative = None
    active = False
    width = 0
    for idx in range(search_width_bins):
        if novelty[idx] > 1:
            width = width + 1 if active else 1
            active = True
        elif active:
            if width > min_width:
                negative = (idx - width, idx)
                break
            width = 0
            active = False

    positive = None
    active = False
    width = 0
    for idx in range(len(novelty) - 1, len(novelty) - search_width_bins - 1, -1):
        if novelty[idx] > 1:
            width = width + 1 if active else 1
            active = True
        elif active:
            if width > min_width:
                positive = (idx, idx + width)
                break
            width = 0
            active = False

    if negative is not None and negative[1] > 0:
        lower, upper = negative
        threshold = abs(edges[upper + 1])
        tolerance = (edges[upper + 1] - edges[lower]) / 2.0
        if _clip_interval(-values, _find_peaks(-values, threshold), tolerance) is not None:
            return True
    if positive is not None and positive[0] > 0:
        lower, upper = positive
        threshold = edges[lower]
        tolerance = (edges[upper + 1] - edges[lower]) / 2.0
        if _clip_interval(values, _find_peaks(values, threshold), tolerance) is not None:
            return True
    return False


def _clip_features(traces):
    """Compute the three boolean features that feed the original ClipNet."""
    maximum, histogram, ping = False, False, False
    for data in traces:
        trimmed = _trim_tail(data)
        if not len(trimmed):
            continue
        # Upstream MaxAmp subtracts a constant trend (mean).
        maximum = maximum or bool(np.max(np.abs(trimmed - np.mean(trimmed))) > 6e6)
        if not histogram:
            histogram = bool(_histogram_feature(trimmed))
        if not ping and len(trimmed) > 1:
            # Preserve gmprocess Ping's original range expression.
            data_range = abs(float(np.max(trimmed))) - float(np.min(trimmed))
            ping = bool(np.any(np.abs(np.diff(trimmed)) > 0.57 * data_range))
        if maximum and histogram and ping:
            break
    return {"max_amp": maximum, "histogram": histogram, "ping": ping}


def check_clipping(stream, *, magnitude, distance_km, threshold=0.2, extrapolate=False):
    """Non-mutating ClipNet screening of a raw-count ObsPy Stream/Trace.

    Parameters
    ----------
    stream : obspy.Stream or obspy.Trace (or a sequence of Trace-like objects)
        Non-response-corrected, *raw digitizer counts*. Prefer three complete
        same-station components; the model evaluates the station as a whole.
        Do not pass displacement, velocity, or acceleration after deconvolution.
    magnitude : float
        Event magnitude.
    distance_km : float
        Source-to-station epicentral distance, km.
    threshold : float, default 0.2
        ClipNet cutoff used by USGS gmprocess.
    extrapolate : bool, default False
        If False, skip the network classifier outside its calibrated magnitude
        and epicentral-distance range (return NaN probability). If True,
        reproduce the upstream boundary-clamped network prediction. The model
        itself is not mathematically extrapolated.

    Returns
    -------
    dict
        ``clipped``, ``probability``, ``threshold``, ``features`` and
        ``extrapolated``. No ``trace.fail`` side effects or MouseTrap call.

    Notes
    -----
    Intended as a *first-stage* classifier for broadband raw counts.
    Gaps, masked samples, clipped-on-the-wire values, or response-corrected
    amplitudes must not be passed to this function; inspect separately.
    """
    threshold = float(threshold)
    magnitude, distance_km = float(magnitude), float(distance_km)
    if not np.isfinite([magnitude, distance_km]).all() or distance_km < 0:
        raise ValueError("magnitude and nonnegative distance_km must be finite.")
    if not np.isfinite(threshold) or not (0 < threshold < 1):
        raise ValueError("threshold must be finite and strictly between 0 and 1.")
    if hasattr(stream, "data"):
        items = [stream]
    else:
        items = list(stream)
    if not items:
        raise ValueError("stream must contain at least one trace.")
    traces = []
    for trace in items:
        if not hasattr(trace, "data"):
            raise TypeError("stream items must be ObsPy Trace-like objects with data arrays.")
        if np.ma.isMaskedArray(trace.data) and np.any(np.ma.getmaskarray(trace.data)):
            raise ValueError("Clipping cannot be evaluated on masked/gapped traces.")
        values = np.asarray(trace.data, dtype=float)
        if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
            raise ValueError("Each trace must have >=3 finite, unmasked raw-count samples.")
        traces.append(values)
    features = _clip_features(traces)
    in_domain = 4.0 <= float(magnitude) <= 8.8 and 0.0 <= float(distance_km) <= 445.0
    evaluated = in_domain or bool(extrapolate)
    probability = clipnet_probability(magnitude, distance_km, **features) if evaluated else float("nan")
    return {
        "clipped": bool(evaluated and probability >= threshold),
        "probability": probability,
        "threshold": threshold,
        "features": features,
        "out_of_domain": not in_domain,
        "extrapolated": bool(not in_domain and evaluated),
        "evaluated": evaluated,
    }


# The checks below are deliberately separate from BayesISOLA's downstream
# MouseTrap detector. They inspect raw recordings before station selection.
DEFAULT_WAVEFORM_QC = {
    "enabled": True,
    "clipping": True,
    "ClipNet_extrapolation": False,
    "ClipNet_threshold": 0.2,
    "detect_mouse": True,
    "gaps": True,
    "flatline": True,
    "snr": False,
}


def normalize_waveform_qc(options=None):
    """Return the validated, backwards-compatible waveform QC configuration.

    ``None`` and ``False`` leave the legacy acquisition behaviour unchanged;
    ``True`` and a mapping enable the selected checks. An enabled ``snr``
    produces a band-limited diagnostic and, when post-QC azimuthal selection is
    requested, a tie-breaker. It is *not* an automatic rejection criterion.

    ``ClipNet_threshold`` sets the classification cutoff (default 0.20); it
    does not modify the pretrained model or its predicted probabilities.

    ``detect_mouse=True`` selects *upstream* native MouseTrap only when the
    parent QC configuration is enabled and the workflow's independent top-level
    ``detect_mouse`` argument is True. Set this QC key False to retain native
    downstream MouseTrap; set the top-level argument False to disable MouseTrap.
    No second detector or duplicate fit is introduced.
    """
    if options is None or options is False:
        return {**DEFAULT_WAVEFORM_QC, "enabled": False}
    if options is True:
        return dict(DEFAULT_WAVEFORM_QC)
    if not isinstance(options, dict):
        from collections.abc import Mapping
        if not isinstance(options, Mapping):
            raise TypeError("waveform_qc must be None, bool, or a mapping.")
    unknown = set(options) - set(DEFAULT_WAVEFORM_QC)
    if unknown:
        raise ValueError(f"Unknown waveform_qc option(s): {sorted(unknown)}")
    config = {**DEFAULT_WAVEFORM_QC, **options}
    for key, value in config.items():
        if key == "ClipNet_threshold":
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError("waveform_qc['ClipNet_threshold'] must be a real number.")
            value = float(value)
            if not np.isfinite(value) or not (0.0 < value < 1.0):
                raise ValueError("waveform_qc['ClipNet_threshold'] must lie strictly between 0 and 1.")
            config[key] = value
        elif not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"waveform_qc[{key!r}] must be bool.")
    return config


def _has_gaps(stream):
    """Gaps and overlaps between miniSEED segments invalidate this candidate."""
    gaps = stream.get_gaps() if callable(getattr(stream, "get_gaps", None)) else []
    return bool(gaps)


def _has_active_flatline(trace, *, p_time=None, minimum_s=0.5):
    """Flag a sustained constant *signal* in raw counts, not quiet pre-P zeros.

    Continuous identical samples in the high-amplitude portion of the recording
    are suspicious of a stuck digitizer / hard saturation. The threshold is
    deliberately conservative to avoid rejecting quantized low-amplitude noise.
    """
    values = np.asarray(trace.data, dtype=float)
    if values.size < 3 or not np.isfinite(values).all():
        return True
    sr = float(trace.stats.sampling_rate)
    if not np.isfinite(sr) or sr <= 0:
        return True
    start = 0
    if p_time is not None:
        start = max(0, int(np.ceil(float(p_time - trace.stats.starttime) * sr)))
    if start >= values.size - 1:
        return False
    segment = values[start:]
    peak = float(np.max(np.abs(segment)))
    if peak <= 0:
        return True
    same = np.diff(segment) == 0
    if not np.any(same):
        return False
    changes = np.flatnonzero(np.diff(np.r_[False, same, False]))
    required = max(10, int(np.ceil(minimum_s * sr)))
    for left, right in changes.reshape(-1, 2):
        if right - left + 1 >= required and abs(segment[left]) >= 0.02 * peak:
            return True
    return False


def _frequency_band_snr_db(stream, *, origin_time, p_arrival_s, freqmin, freqmax):
    """Power ratio from equal-length pre-P and post-P windows in the CMT band.

    Uses theoretical iasp91 P arrivals supplied by the acquisition layer. If
    less than one 1/fmin cycle is available in either interval, returns NaN
    rather than reporting a spurious low-frequency SNR. No clipping or gating
    decision depends on this exploratory diagnostic.
    """
    from scipy.signal import welch

    if origin_time is None or p_arrival_s is None or not np.isfinite(p_arrival_s):
        return float("nan")
    if not 0 < freqmin < freqmax:
        return float("nan")
    p = origin_time + float(p_arrival_s)
    estimates = []
    for trace in stream:
        sr = float(trace.stats.sampling_rate)
        noise_end = p - 5.0
        signal_start = p + 2.0
        duration = min(120.0, float(noise_end - trace.stats.starttime), float(trace.stats.endtime - signal_start))
        if duration < max(20.0, 1.0 / freqmin):
            continue
        n = int(np.floor(duration * sr))
        if n < 32:
            continue
        a = np.asarray(trace.data, dtype=float)
        i_noise = int(np.round(float(noise_end - trace.stats.starttime) * sr))
        i_signal = int(np.round(float(signal_start - trace.stats.starttime) * sr))
        noise = a[max(0, i_noise - n):i_noise]
        signal = a[i_signal:i_signal + n]
        if len(noise) != n or len(signal) != n:
            continue
        noise = noise - np.mean(noise)
        signal = signal - np.mean(signal)
        f, pn = welch(noise, fs=sr, nperseg=n, detrend=False)
        _, ps = welch(signal, fs=sr, nperseg=n, detrend=False)
        band = (f >= freqmin) & (f <= freqmax)
        if not np.any(band):
            continue
        noise_power = float(np.sum(pn[band]))
        signal_power = float(np.sum(ps[band]))
        if noise_power > 0 and signal_power > 0:
            estimates.append(10.0 * np.log10(signal_power / noise_power))
    return float(np.median(estimates)) if estimates else float("nan")


def assess_waveform_quality(stream, *, magnitude, distance_km, channel_prefix,
                            options=None, origin_time=None, p_arrival_s=None,
                            freqmin=0.02, freqmax=0.05):
    """Check a station's *raw-count* triplet without modifying its waveforms.

    ClipNet (Kleckner et al. 2022, USGS gmprocess) is evaluated for all raw
    channel families, including strong-motion HN/BN/EN, as in current gmprocess.
    Its performance for different instrument types should nevertheless be
    validated on representative field data. SNR is diagnostic only, not a veto,
    and MouseTrap is never called here. MouseTrap evaluation may be performed
    separately by the optional upstream wrapper using the original detector.
    """
    config = normalize_waveform_qc(options)
    result = {
        "qc_passed": True, "qc_reason": "", "qc_components": len(stream),
        "qc_clipped": False, "qc_clipnet_probability": float("nan"),
        "qc_clipnet_applicability": "disabled", "qc_clipnet_extrapolated": False,
        "qc_clipnet_out_of_domain": False, "qc_clipnet_threshold": config["ClipNet_threshold"],
        "qc_gaps": False, "qc_flatline": False, "qc_snr_db": float("nan"),
    }
    if not config["enabled"]:
        return result
    if len(stream) != 3:
        result["qc_passed"] = False
        result["qc_reason"] = "incomplete_components"
        return result

    # Missing or non-finite samples cannot be classified as ordinary noise.
    for trace in stream:
        values = trace.data
        if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
            result["qc_gaps"] = True
        elif not np.isfinite(np.asarray(values, dtype=float)).all():
            result["qc_gaps"] = True
    result["qc_gaps"] |= _has_gaps(stream)
    if config["gaps"] and result["qc_gaps"]:
        result["qc_reason"] = "gaps_or_nonfinite_samples"
        result["qc_passed"] = False
        return result

    if config["clipping"]:
        prefix = str(channel_prefix).upper()[:2]
        result["qc_clipnet_applicability"] = "accelerometer" if prefix in {"HN", "BN", "EN"} else "broadband"
        clip = check_clipping(stream, magnitude=magnitude, distance_km=distance_km,
                              threshold=config["ClipNet_threshold"],
                              extrapolate=config["ClipNet_extrapolation"])
        if not clip["evaluated"]:
            result["qc_clipnet_applicability"] = "out_of_domain"
        result["qc_clipnet_out_of_domain"] = bool(clip["out_of_domain"])
        result["qc_clipped"] = bool(clip["clipped"])
        result["qc_clipnet_probability"] = float(clip["probability"])
        result["qc_clipnet_extrapolated"] = bool(clip["extrapolated"])
        if result["qc_clipped"]:
            result["qc_reason"] = "clipnet"
            result["qc_passed"] = False
            return result

    if config["flatline"]:
        p = origin_time + float(p_arrival_s) if origin_time is not None and p_arrival_s is not None and np.isfinite(p_arrival_s) else None
        result["qc_flatline"] = any(_has_active_flatline(tr, p_time=p) for tr in stream)
        if result["qc_flatline"]:
            result["qc_reason"] = "flatline"
            result["qc_passed"] = False
            return result

    if config["snr"]:
        result["qc_snr_db"] = _frequency_band_snr_db(
            stream, origin_time=origin_time, p_arrival_s=p_arrival_s,
            freqmin=float(freqmin), freqmax=float(freqmax),
        )
    return result


def assess_mouse_quality(stream, *, origin_time, distance_km, mouse_s=70.0):
    """Run the *native* MouseTrap detector once on a raw three-component record.

    Uses ``BayesISOLA._mouse.detect_mouse`` with a minimal station context, so
    the published onset search, fitted amplitudes, fit thresholds and component
    decisions are identical to downstream BayesISOLA. The input is copied;
    response removal, filtering and the inverse problem are not performed.

    Result ``qc_mouse_use*`` flags can be cached in the station table and applied
    directly to ``inputs.stations_index`` after waveform loading. Missing PAZ
    stages are recorded as unevaluated, not silently classified as clean.

    ``mouse_s`` is the minimum pre-origin coverage required before attempting
    early fitting (default 70 s, matching the historical onset-search support).
    Shorter values are user-controlled but can weaken pre-event constraints;
    numerical fit errors remain unevaluated, not evidence of a disturbance.
    """
    from types import SimpleNamespace
    from BayesISOLA._mouse import detect_mouse, _mouse_response_paz

    mouse_s = float(mouse_s)
    if not np.isfinite(mouse_s) or mouse_s < 0:
        raise ValueError("mouse_s must be a finite number of seconds >= 0.")
    defaults = {f"qc_mouse_use{component}": True for component in "ZNE"}
    defaults.update(qc_mouse_status="not_evaluated", qc_mouse_components=3, qc_mouse_log="")
    if len(stream) != 3:
        defaults.update(qc_mouse_status="incomplete_components", qc_mouse_components=0)
        return defaults
    if _mouse_response_paz(stream[0]) is None:
        defaults["qc_mouse_status"] = "no_poles_zeros"
        return defaults
    # The default 70 s reflects native MouseTrap's fit_t1=-20 s and 50 s
    # template-search support. Users may explicitly request less with mouse_s,
    # but short records can produce unreliable fits. Never treat an unavailable
    # fit as evidence of an instrumental disturbance.
    if (min(float(origin_time - tr.stats.starttime) for tr in stream) < mouse_s
            or min(float(tr.stats.endtime - origin_time) for tr in stream) < 60.0 + float(distance_km) * 1000.0 / 1200.0):
        defaults["qc_mouse_status"] = "insufficient_window"
        return defaults
    stats = stream[0].stats
    station_key = "_".join((str(stats.network), str(stats.station), str(stats.location), str(stats.channel)[:2]))
    entry = {"dist": float(distance_km) * 1000.0, **{f"use{c}": True for c in "ZNE"}}
    context = SimpleNamespace(
        data_raw=[stream.copy()], event={"t": origin_time}, stations_index={station_key: entry},
        logtext={}, outdir=".", log=lambda *args, **kwargs: None,
    )
    try:
        detect_mouse(context, figures=False, update=True)
    except Exception as exc:
        # Invalid/unsupported metadata must not become a false-positive Mouse
        # rejection. Store an explicit diagnostic and retain the original flags.
        defaults.update(qc_mouse_status="error", qc_mouse_log=f"{type(exc).__name__}: {exc}")
        return defaults
    if "MOUSE detecting problem" in context.logtext.get("mouse", ""):
        # A fit exception is not evidence of a physical disturbance. Preserve
        # the legacy downstream detector unchanged, but do not use a failed
        # *preselection* fit to choose against a station or channel family.
        defaults.update(qc_mouse_status="fit_error", qc_mouse_log=context.logtext["mouse"])
        return defaults
    flags = {f"qc_mouse_use{c}": bool(entry[f"use{c}"]) for c in "ZNE"}
    flags.update(qc_mouse_status="evaluated", qc_mouse_components=sum(flags.values()),
                 qc_mouse_log=context.logtext.get("mouse", ""))
    return flags


def cached_mouse_quality(stream, *, origin_time, distance_km, waveform_path, stationxml_path, mouse_s=70.0):
    """Load or compute native MouseTrap component flags for unchanged raw inputs.

    A SHA-256 signature covers both files, origin time, station distance,
    ``mouse_s`` and the MouseTrap cache schema. The on-disk sidecar is optional; within an inversion
    the returned flags are also carried in the station table and applied without
    re-running MouseTrap downstream. No corrected waveform is cached.
    """
    import hashlib
    import json
    import os

    waveform_path, stationxml_path = Path(waveform_path), Path(stationxml_path)
    sidecar = waveform_path.with_suffix(waveform_path.suffix + ".mouse_qc.json")
    mouse_s = float(mouse_s)
    if not np.isfinite(mouse_s) or mouse_s < 0:
        raise ValueError("mouse_s must be a finite number of seconds >= 0.")
    digest = hashlib.sha256(b"BayesISOLA-MouseTrap-v0.4.0-cache2")
    for source in (waveform_path, stationxml_path):
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    digest.update(f"{origin_time}|{float(distance_km):.9f}|{mouse_s:.9f}".encode())
    signature = digest.hexdigest()
    if sidecar.is_file():
        try:
            stored = json.loads(sidecar.read_text(encoding="utf-8"))
            if stored.get("signature") == signature and isinstance(stored.get("result"), dict):
                return {**stored["result"], "qc_mouse_cached": True}
        except (OSError, ValueError, TypeError):
            pass
    result = assess_mouse_quality(stream, origin_time=origin_time, distance_km=distance_km, mouse_s=mouse_s)
    result["qc_mouse_cached"] = False
    temporary = sidecar.with_suffix(sidecar.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps({"signature": signature, "result": result}), encoding="utf-8")
        os.replace(temporary, sidecar)
    finally:
        temporary.unlink(missing_ok=True)
    return result
