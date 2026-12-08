"""Standalone raw-count QC tests. Run with pytest, no gmprocess required."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

source = Path(__file__).resolve().parents[1] / 'BayesISOLA' / 'waveform_qc.py'
spec = importlib.util.spec_from_file_location('waveform_qc_new', source)
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)

class Trace:
    def __init__(self, data, sr=100, start=0):
        self.data = np.asarray(data)
        self.stats = SimpleNamespace(sampling_rate=sr, starttime=float(start), endtime=float(start)+(len(data)-1)/sr)

class Stream(list):
    def get_gaps(self): return []

def test_default_qc_optin_and_validation():
    assert qc.normalize_waveform_qc(None)['enabled'] is False
    assert qc.normalize_waveform_qc(True)['snr'] is False
    assert qc.normalize_waveform_qc({'snr': True})['snr'] is True
    with pytest.raises(ValueError): qc.normalize_waveform_qc({'unknown': True})

def test_clear_saturation_hh_is_rejected_and_accelerometer_not_used_by_clipnet():
    rng = np.random.default_rng(42)
    waveform = np.r_[rng.normal(0, 100, 4000), np.full(1500, 6e7), rng.normal(0, 200, 4500)]
    inputstream = Stream([Trace(waveform, start=-50)] * 3)
    result = qc.assess_waveform_quality(inputstream, magnitude=7.8, distance_km=31,
                                        channel_prefix='HH', options=True, origin_time=0, p_arrival_s=10)
    assert result['qc_clipped'] is True
    assert result['qc_passed'] is False
    assert result['qc_clipnet_probability'] >= 0.2
    result_hn = qc.assess_waveform_quality(inputstream, magnitude=7.8, distance_km=31,
                                           channel_prefix='HN', options={'flatline': False}, origin_time=0, p_arrival_s=10)
    assert result_hn['qc_clipnet_applicability'] == 'accelerometer'
    assert result_hn['qc_clipped'] is True

def test_nonphysical_flatline_after_p_fails_but_pre_p_zeros_do_not():
    rng=np.random.default_rng(8)
    base=np.r_[np.zeros(2000),rng.normal(0,50,8000)]
    st=Stream([Trace(base, start=-20) for _ in range(3)])
    passing = qc.assess_waveform_quality(st, magnitude=6.0, distance_km=30, channel_prefix='HN', options={'clipping':False},
                                         origin_time=0, p_arrival_s=5)
    assert passing['qc_passed'] is True
    bad=base.copy();bad[5000:5250]=10000
    rejected=qc.assess_waveform_quality(Stream([Trace(bad,start=-20) for _ in range(3)]), magnitude=6.0, distance_km=30,
                                         channel_prefix='HN', options={'clipping':False}, origin_time=0, p_arrival_s=5)
    assert rejected['qc_passed'] is False
    assert rejected['qc_reason']=='flatline'

def test_band_limited_snr_is_diagnostic_only():
    rng = np.random.default_rng(120)
    sr=40.0; start=-180.0
    t=start+np.arange(15000)/sr
    x = rng.normal(scale=1, size=len(t)) + np.where(t>20, 6*np.sin(2*np.pi*0.04*t), 0)
    st=Stream([Trace(x, sr=sr,start=start) for _ in range(3)])
    off=qc.assess_waveform_quality(st,magnitude=7.8,distance_km=80,channel_prefix='HN',
                                   options={'snr':False},origin_time=0,p_arrival_s=20,freqmin=0.02,freqmax=0.06)
    on=qc.assess_waveform_quality(st,magnitude=7.8,distance_km=80,channel_prefix='HN',
                                   options={'snr':True},origin_time=0,p_arrival_s=20,freqmin=0.02,freqmax=0.06)
    assert off['qc_passed'] is True and on['qc_passed'] is True
    assert np.isnan(off['qc_snr_db']) and np.isfinite(on['qc_snr_db']) and on['qc_snr_db']>0
