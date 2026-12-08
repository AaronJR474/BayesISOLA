"""ClipNet cutoff regression: expose selection policy without changing USGS probabilities.

This test imports the standalone module without requiring ObsPy/gmprocess.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


MODULE = Path(__file__).resolve().parents[1] / "BayesISOLA" / "waveform_qc.py"
spec = importlib.util.spec_from_file_location("_clipnet_threshold_test", MODULE)
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)


class FakeTrace:
    def __init__(self, data):
        self.data = np.asarray(data)


def test_default_and_configurable_threshold():
    baseline = qc.normalize_waveform_qc({"enabled": True})
    assert baseline["ClipNet_threshold"] == pytest.approx(0.2)
    assert qc.normalize_waveform_qc({"ClipNet_threshold": 0.5})["ClipNet_threshold"] == pytest.approx(0.5)
    assert qc.normalize_waveform_qc(False)["enabled"] is False


@pytest.mark.parametrize("invalid", [-0.5, 0, 1, 5, np.nan, np.inf])
def test_threshold_rejects_values_outside_probability_domain(invalid):
    with pytest.raises(ValueError, match="ClipNet_threshold"):
        qc.normalize_waveform_qc({"ClipNet_threshold": invalid})


@pytest.mark.parametrize("invalid", [True, False, "0.5", None])
def test_threshold_rejects_non_numeric_types(invalid):
    with pytest.raises(TypeError, match="ClipNet_threshold"):
        qc.normalize_waveform_qc({"ClipNet_threshold": invalid})


def test_probability_does_not_change_when_cutoff_changes():
    waveform = [FakeTrace(np.random.default_rng(83).normal(0, 20000, 7000).round())]
    low = qc.check_clipping(waveform, magnitude=7.3, distance_km=201.6630574, threshold=0.001)
    high = qc.check_clipping(waveform, magnitude=7.3, distance_km=201.6630574, threshold=0.5)
    assert low["probability"] == pytest.approx(high["probability"], abs=1e-14)
    assert low["clipped"] is True
    assert high["clipped"] is False
    assert high["threshold"] == pytest.approx(0.5)


def test_assessment_reports_effective_cutoff_even_when_disabled():
    result = qc.assess_waveform_quality([], magnitude=7.3, distance_km=50,
                                        channel_prefix="HH", options={"enabled": False, "ClipNet_threshold": 0.42})
    assert result["qc_clipnet_threshold"] == pytest.approx(0.42)
