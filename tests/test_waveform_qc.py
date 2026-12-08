"""ClipNet regression tests against the supplied USGS gmprocess reference.

No gmprocess installation or network access is required. The three neural
reference probabilities are from upstream clipping_ann_test.py; feature flags
were checked against the supplied upstream MaxAmp/Histogram/Ping implementations.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


# Load the module in isolation so the regression tests also work when users
# have not installed BayesISOLA's optional runtime components yet.
_MODULE_PATH = Path(__file__).resolve().parents[1] / "BayesISOLA" / "waveform_qc.py"
_spec = importlib.util.spec_from_file_location("BayesISOLA_waveform_qc", _MODULE_PATH)
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)


class FakeTrace:
    def __init__(self, data):
        self.data = data


@pytest.mark.parametrize("values,expected", [
    ((7.3, 201.6630574, 0, 0, 0), 0.012965727663876212),
    ((7.3, 223.0055032, 0, 1, 0), 0.853443027535108),
    ((5.7, 59.8610546076, 0, 1, 1), 0.9898910827653756),
])
def test_original_clipnet_neural_probabilities(values, expected):
    assert qc.clipnet_probability(*values) == pytest.approx(expected, abs=1e-13)


def test_raw_count_stream_is_unchanged_and_reports_features():
    rng = np.random.default_rng(6541)
    data = rng.normal(scale=200000, size=7000).round().astype(np.int32)
    original = data.copy()
    result = qc.check_clipping([FakeTrace(data)], magnitude=7.3, distance_km=201.6630574)
    assert result["features"] == {"max_amp": False, "histogram": False, "ping": False}
    assert result["probability"] == pytest.approx(0.012965727663876212, abs=1e-13)
    assert result["clipped"] is False
    np.testing.assert_array_equal(data, original)


def test_all_three_features_match_upstream_on_example_signals():
    rng = np.random.default_rng(6541)
    examples = [
        (rng.normal(scale=200000, size=7000).round().astype(np.int32), (False, False, False)),
        (np.r_[np.zeros(2000), np.full(2000, 100000), np.zeros(3000)], (False, False, True)),
        (np.clip(rng.normal(scale=2e6, size=10000), -2e5, 2e5).round().astype(np.int32), (False, True, True)),
        ((np.sin(np.linspace(0, 300, 8000)) * 2e5).round().astype(np.int32), (False, True, False)),
        (np.r_[rng.normal(0, 2e3, 3000), 3e7, rng.normal(0, 2e3, 4000)].round().astype(np.int32), (True, False, True)),
    ]
    for data, expected in examples:
        flags = qc._clip_features([data])
        assert tuple(flags.values()) == expected


def test_station_probability_uses_any_component_clipping():
    rng = np.random.default_rng(18)
    clean = rng.normal(0, 10000, 5000)
    clipped = np.r_[rng.normal(0, 10000, 2500), 3e7, rng.normal(0, 10000, 2499)]
    result = qc.check_clipping([FakeTrace(clean), FakeTrace(clipped)], magnitude=6.5, distance_km=90)
    assert result["features"]["max_amp"] is True
    assert 0 <= result["probability"] <= 1


def test_input_ranges_and_model_extrapolation():
    low = qc.clipnet_probability(2.5, 500, True, False, True)
    limited = qc.clipnet_probability(4.0, 445, True, False, True)
    assert low == pytest.approx(limited)
    data = np.random.default_rng(4).normal(size=8000)
    result = qc.check_clipping(FakeTrace(data), magnitude=9.2, distance_km=1200)
    assert result["out_of_domain"] is True
    assert result["extrapolated"] is False
    assert np.isnan(result["probability"])
    forced = qc.check_clipping(FakeTrace(data), magnitude=9.2, distance_km=1200, extrapolate=True)
    assert forced["extrapolated"] is True
    with pytest.raises(ValueError, match="nonnegative distance_km"):
        qc.clipnet_probability(6.5, -1)
    with pytest.raises(ValueError, match="threshold"):
        qc.check_clipping(FakeTrace(data), magnitude=6.5, distance_km=30, threshold=1.0)
    with pytest.raises(ValueError, match="masked/gapped"):
        qc.check_clipping(FakeTrace(np.ma.array(data, mask=np.r_[True, np.zeros(len(data)-1, dtype=bool)])), magnitude=6.5, distance_km=30)
    with pytest.raises(ValueError, match="finite"):
        qc.check_clipping(FakeTrace(np.array([1., 2., np.nan])), magnitude=6.5, distance_km=30)


def test_no_transient_or_mousetrap_processing():
    """The clipping module must not silently run MouseTrap or other QC."""
    names = {name.lower() for name in qc.check_clipping.__code__.co_names}
    assert "mousetrap" not in names and "snr" not in names
