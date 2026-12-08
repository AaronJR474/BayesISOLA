"""MouseTrap release regressions: preserve the native algorithm and cache flags.

All tests run without a FDSN server. The legacy source is not modified by this
release; the early stage delegates to BayesISOLA._mouse.detect_mouse itself.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "BayesISOLA"


@pytest.fixture
def modules(monkeypatch):
    pkg = types.ModuleType("BayesISOLA")
    pkg.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, "BayesISOLA", pkg)
    # Fake only the ObsPy class imports used in MouseTrap.py, not its numerical
    # methods: tests exercise the actual, original spectral-template algorithm.
    obspy = types.ModuleType("obspy")
    core = types.ModuleType("obspy.core")
    stream_module = types.ModuleType("obspy.core.stream")

    class Trace:
        def __init__(self, samples, component, response, paz, *, start=0., station="AAA", location="10", rate=10.):
            self.data = np.asarray(samples, dtype=float)
            self.stats = SimpleNamespace(starttime=float(start), endtime=float(start) + (len(samples)-1) / rate,
                sampling_rate=rate, delta=1/rate, channel="HH"+component, network="NZ", station=station,
                location=location, paz=paz, response=response)

        def __len__(self):
            return self.data.size

    class Stream(list):
        def copy(self):
            import copy
            return copy.deepcopy(self)

        def integrate(self):
            for trace in self:
                trace.data = np.cumsum(trace.data) * trace.stats.delta

        def decimate(self, factor):
            for trace in self:
                trace.data = trace.data[::factor]
                trace.stats.sampling_rate /= factor
                trace.stats.delta *= factor
                trace.stats.endtime = trace.stats.starttime + (len(trace.data)-1)*trace.stats.delta

    stream_module.Stream = Stream
    stream_module.Trace = Trace
    core.stream = stream_module
    core.Trace = Trace
    core.UTCDateTime = float
    for name, mod in (("obspy", obspy), ("obspy.core", core), ("obspy.core.stream", stream_module)):
        monkeypatch.setitem(sys.modules, name, mod)
    obspy.Stream, obspy.Trace, obspy.UTCDateTime = Stream, Trace, float
    instances = {}
    for name in ("MouseTrap", "_mouse", "waveform_qc"):
        spec = importlib.util.spec_from_file_location("BayesISOLA."+name, ROOT / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "BayesISOLA."+name, mod)
        spec.loader.exec_module(mod)
        instances[name] = mod
    return SimpleNamespace(**instances, Trace=Trace, Stream=Stream)


def _data(modules, units="m/s", length=2400):
    paz = SimpleNamespace(zeros=[0j], poles=[-1+1j, -1-1j], gain=1.2, sensitivity=20000.)
    response = SimpleNamespace(instrument_sensitivity=SimpleNamespace(input_units=units))
    t = np.arange(length)/10.
    data = 100. * np.sin(.07*t) + 400*np.exp(-((t-90)/8)**2)
    traces = modules.Stream(modules.Trace(data * (i+1)/3, c, response, paz)
                            for i,c in enumerate('ZNE'))
    return traces


def test_velocity_response_unchanged_and_acceleration_zero_conversion(modules):
    vel = _data(modules, "m/s")[0]
    acc = _data(modules, "m/s**2")[0]
    original_zeros = list(acc.stats.paz.zeros)
    m = modules._mouse
    assert m._mouse_response_paz(vel) is vel.stats.paz
    converted = m._mouse_response_paz(acc)
    assert len(converted.zeros) == len(original_zeros) + 1
    assert converted.zeros[-1] == 0j
    assert acc.stats.paz.zeros == original_zeros
    assert converted.gain == acc.stats.paz.gain
    assert converted.sensitivity == acc.stats.paz.sensitivity


def test_native_mouse_wrapper_called_once_early_and_nonmutating(modules, monkeypatch):
    raw = _data(modules, length=4300)
    original = [tr.data.copy() for tr in raw]
    calls = []
    def fake_native(context, *, figures, update):
        calls.append((figures, update))
        context.stations_index['NZ_AAA_10_HH']['useE'] = False
        context.logtext['mouse'] = '  AAA HHE: MOUSE detected\n'
    monkeypatch.setattr(modules._mouse, 'detect_mouse', fake_native)
    result = modules.waveform_qc.assess_mouse_quality(raw, origin_time=100., distance_km=30.)
    assert calls == [(False, True)]
    assert result['qc_mouse_status'] == 'evaluated'
    assert result['qc_mouse_components'] == 2
    assert [result[f'qc_mouse_use{c}'] for c in 'ZNE'] == [True,True,False]
    for tr, saved in zip(raw, original):
        np.testing.assert_array_equal(tr.data, saved)


def test_cached_mouse_avoids_second_fit_and_invalidates_on_change(modules, monkeypatch, tmp_path):
    raw = _data(modules)
    waveform = tmp_path/'NZ.AAA.10.HH.mseed'
    stationxml = tmp_path/'NZ.AAA.10.HH.xml'
    waveform.write_bytes(b'raw-1')
    stationxml.write_bytes(b'response-1')
    call_count = []
    def fake_assess(*args, **kwargs):
        call_count.append(1)
        return {'qc_mouse_status': 'evaluated', 'qc_mouse_components': 2,
                'qc_mouse_useZ': True, 'qc_mouse_useN': False, 'qc_mouse_useE': True}
    monkeypatch.setattr(modules.waveform_qc, 'assess_mouse_quality', fake_assess)
    kwargs = dict(origin_time=20., distance_km=30., waveform_path=waveform, stationxml_path=stationxml)
    one = modules.waveform_qc.cached_mouse_quality(raw, **kwargs)
    two = modules.waveform_qc.cached_mouse_quality(raw, **kwargs)
    assert [one['qc_mouse_cached'],two['qc_mouse_cached']] == [False,True]
    assert len(call_count) == 1
    stationxml.write_bytes(b'response-2')
    three = modules.waveform_qc.cached_mouse_quality(raw, **kwargs)
    assert three['qc_mouse_cached'] is False
    assert len(call_count) == 2


def test_mouse_missing_paz_is_not_false_rejection(modules):
    stream = _data(modules)
    stream[0].stats.paz = None
    stream[0].stats.response = None
    out = modules.waveform_qc.assess_mouse_quality(stream, origin_time=40., distance_km=20.)
    assert out['qc_mouse_status'] == 'no_poles_zeros'
    assert out['qc_mouse_components'] == 3


def test_clipnet_out_of_domain_toggle(modules):
    rng = np.random.default_rng(18)
    samples = rng.normal(0, 1, size=1000)
    st = modules.Stream([SimpleNamespace(data=samples)])
    qc = modules.waveform_qc
    skipped = qc.check_clipping(st, magnitude=7.8, distance_km=614., extrapolate=False)
    assert skipped['out_of_domain'] and not skipped['evaluated']
    assert np.isnan(skipped['probability']) and skipped['clipped'] is False
    evaluated = qc.check_clipping(st, magnitude=7.8, distance_km=614., extrapolate=True)
    assert evaluated['extrapolated'] and evaluated['evaluated']
    assert np.isfinite(evaluated['probability'])
    assert qc.normalize_waveform_qc({'ClipNet_extrapolation':False})['ClipNet_extrapolation'] is False


def test_preselection_mouse_component_rank_and_downstream_reuse(modules, monkeypatch):
    # No BayesISOLA inversion is needed to test the explicit native flag mapping.
    pkg = sys.modules['BayesISOLA']
    diagnostics = types.ModuleType('BayesISOLA._diagnostics')
    for name in ('plot_adaptive_history','plot_cmt_summary','plot_posterior_summary','plot_station_fit_summary','plot_station_qc','plot_uncertainty_summary','summarize_uncertainty'):
        setattr(diagnostics, name, lambda *args,**kwargs:None)
    reports = types.ModuleType('BayesISOLA._report'); reports.write_html_report=lambda *args,**kwargs:None
    monkeypatch.setitem(sys.modules, 'BayesISOLA._diagnostics', diagnostics)
    monkeypatch.setitem(sys.modules, 'BayesISOLA._report', reports)
    spec = importlib.util.spec_from_file_location('BayesISOLA.workflows', ROOT/'workflows.py')
    wf = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'BayesISOLA.workflows', wf)
    spec.loader.exec_module(wf)
    table = pd.DataFrame([
        dict(network='NZ',station=sta,location='10',channel_prefix='HH',distance_km=dist,azimuth_deg=17,
             qc_components=3,qc_mouse_components=comps)
        for sta,dist,comps in [('A',20,1),('B',50,3),('C',80,2)]
    ])
    selected,_ = wf._apply_station_controls(table,drop_stations=None,
        azimuth_config=wf._normalize_azimuth_control({'azimuth_selection':True,'azimuth_min_sectors':1,
            'azimuth_max_stations_per_sector':2,'minimum_stations':2}),channel_priority=('HH',),channels=('HH?',),
        magnitude=7.8,event_lat=-42,event_lon=173,azimuth_selection_after_qc=True)
    assert set(selected.station) == {'B','C'}
    entries = {'NZ_B_10_HH':{'useZ':True,'useN':True,'useE':True}}
    ctx = SimpleNamespace(stations_index=entries,logtext={},log=lambda *args,**kwargs:None)
    loaded = pd.DataFrame([dict(network='NZ',station='B',location='10',channel_prefix='HH',
        qc_mouse_status='evaluated', qc_mouse_useZ=True,qc_mouse_useN=False,qc_mouse_useE=True)])
    wf._apply_cached_mouse_flags(ctx,loaded)
    assert [entries['NZ_B_10_HH']['use'+x] for x in 'ZNE'] == [True,False,True]


@pytest.mark.parametrize('units', ['m/s', 'm/s**2'])
def test_native_mouse_synthetic_acceleration_step(modules, units):
    """Exercise the *real* original MouseTrap numerical fit and detector, not
    mocked detections. Known synthetic acceleration step must be recovered by
    both velocity and acceleration response paths with the same amplitude.
    """
    paz = SimpleNamespace(zeros=[0j], poles=[-1+1j,-1-1j], gain=1.2, sensitivity=20000.)
    response = SimpleNamespace(instrument_sensitivity=SimpleNamespace(input_units=units))
    effective = SimpleNamespace(zeros=paz.zeros + ([0j] if units=='m/s**2' else []),
                                poles=paz.poles, gain=paz.gain, sensitivity=paz.sensitivity)
    source = modules.MouseTrap.mouse(fit_time_before=50, fit_time_after=60)
    source.create(effective, length=1500, dt=0.1, onset=60)
    displacement = np.zeros(4300)
    # Mouse onset at t=110 s: template onset is 60 s, shift by 50 s.
    shift = 500
    count = min(4300-shift,len(source.mouse))
    displacement[shift:shift+count] = source.mouse[:count].real
    raw = np.diff(np.r_[0,displacement]) / 0.1
    stream = modules.Stream()
    for component in 'ZNE':
        trace = modules.Trace(raw.copy(), component, response,
            SimpleNamespace(zeros=list(paz.zeros),poles=paz.poles,gain=paz.gain,sensitivity=paz.sensitivity),
            station='AAA', start=0., rate=10.)
        stream.append(trace)
    result = modules.waveform_qc.assess_mouse_quality(stream, origin_time=100., distance_km=31.)
    assert result['qc_mouse_status'] == 'evaluated'
    assert result['qc_mouse_components'] == 0
    assert 'MOUSE detected' in result['qc_mouse_log']
    assert 'fit:    1.00' in result['qc_mouse_log']
    # No original waveforms/response structures were modified.
    assert stream[0].stats.paz.zeros == [0j]
    np.testing.assert_array_equal(stream[0].data, raw)


def test_native_mouse_short_pre_event_window_is_unevaluated(modules):
    # Synthetic record starts 24 s before origin (less than default 70 s).
    # The native fitter then constrains fit_time_before and may spuriously
    # declare a disturbance preceding the earthquake. Early QC must not veto.
    stream = _data(modules, length=3700)
    out = modules.waveform_qc.assess_mouse_quality(stream, origin_time=24., distance_km=31.)
    assert out['qc_mouse_status'] == 'insufficient_window'
    assert out['qc_mouse_components'] == 3


def test_upstream_mouse_s_override_controls_coverage_guard(modules, monkeypatch):
    """The configurable acquisition minimum also governs early Mouse screening."""
    raw = _data(modules, length=3700)
    calls = []
    def native_detector(context, *, figures, update):
        calls.append(1)
        context.logtext["mouse"] = ""
    monkeypatch.setattr(modules._mouse, "detect_mouse", native_detector)
    assert modules.waveform_qc.assess_mouse_quality(
        raw, origin_time=24., distance_km=31., mouse_s=70.
    )["qc_mouse_status"] == "insufficient_window"
    assert calls == []
    assert modules.waveform_qc.assess_mouse_quality(
        raw, origin_time=24., distance_km=31., mouse_s=20.
    )["qc_mouse_status"] == "evaluated"
    assert len(calls) == 1
    with pytest.raises(ValueError, match="mouse_s"):
        modules.waveform_qc.assess_mouse_quality(raw, origin_time=24., distance_km=31., mouse_s=-1)


def test_mouse_cache_invalidates_when_requested_pre_event_changes(modules, monkeypatch, tmp_path):
    """Never reuse an early Mouse result computed with another pre-event guard."""
    raw = _data(modules)
    mseed, stationxml = tmp_path / "wave.mseed", tmp_path / "response.xml"
    mseed.write_bytes(b"waveform")
    stationxml.write_bytes(b"response")
    calls = []
    def assessor(*args, **kwargs):
        calls.append(kwargs["mouse_s"])
        return {"qc_mouse_status": "evaluated", "qc_mouse_components": 3}
    monkeypatch.setattr(modules.waveform_qc, "assess_mouse_quality", assessor)
    kws = dict(origin_time=30., distance_km=60., waveform_path=mseed, stationxml_path=stationxml)
    result_70 = modules.waveform_qc.cached_mouse_quality(raw, **kws, mouse_s=70.)
    cached_70 = modules.waveform_qc.cached_mouse_quality(raw, **kws, mouse_s=70.)
    result_30 = modules.waveform_qc.cached_mouse_quality(raw, **kws, mouse_s=30.)
    assert [result_70["qc_mouse_cached"], cached_70["qc_mouse_cached"], result_30["qc_mouse_cached"]] == [False, True, False]
    assert calls == [70., 30.]


def test_qc_mouse_mode_can_be_selected_without_duplicate_detector(modules, monkeypatch):
    """The nested QC key chooses stage; the native detector is a global switch."""
    norm = modules.waveform_qc.normalize_waveform_qc
    assert norm(None)["enabled"] is False
    assert norm(True)["detect_mouse"] is True
    assert norm({"detect_mouse": False})["detect_mouse"] is False
    with pytest.raises(TypeError):
        norm({"detect_mouse": "False"})
    with pytest.raises(ValueError):
        norm({"mouse_stage": "upstream"})

    import inspect
    import ast
    source = (ROOT / "workflows.py").read_text()
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_auto_cmt")
    args = [a.arg for a in fn.args.kwonlyargs]
    assert "mouse_stage" not in args
    assert "mouse_s" in args
    assert fn.args.kw_defaults[args.index("mouse_s")].value == 70.0

    # Import the workflow with stub diagnostics, then exercise its actual
    # stage/window resolver with every public mode combination.
    from types import ModuleType
    from types import SimpleNamespace
    pkg = sys.modules["BayesISOLA"]
    diagnostic = ModuleType("BayesISOLA._diagnostics")
    for name in ("plot_adaptive_history", "plot_cmt_summary", "plot_posterior_summary", "plot_station_fit_summary", "plot_station_qc", "plot_uncertainty_summary", "summarize_uncertainty"):
        setattr(diagnostic, name, lambda *a, **k: None)
    report = ModuleType("BayesISOLA._report")
    report.write_html_report = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "BayesISOLA._diagnostics", diagnostic)
    monkeypatch.setitem(sys.modules, "BayesISOLA._report", report)
    spec = importlib.util.spec_from_file_location("BayesISOLA.workflows", ROOT / "workflows.py")
    wf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wf)
    cases = [
        (True, None, False, 70.),           # native legacy calls stay downstream
        (True, {"enabled": False}, False, 70.),
        (True, {"enabled": True}, True, 70.),
        (True, {"enabled": True, "detect_mouse": False}, False, 35.),
        (False, {"enabled": True}, False, 0.),
    ]
    for enabled, opts, expected_upstream, expected_min in cases:
        config = norm(opts)
        upstream, t_min = wf._resolve_mouse_policy(enabled, config, 35. if expected_min == 35. else 70.)
        assert upstream is expected_upstream
        assert t_min == expected_min
    with pytest.raises(ValueError, match="mouse_s"):
        wf._resolve_mouse_policy(True, norm(True), float("nan"))


def test_mouse_minimum_window_respects_covariance_and_same_stage_policy(modules, monkeypatch):
    """Mouse acquisition minimum is independent of covariance and QC stage."""
    import importlib.util
    import sys
    from types import ModuleType

    for modname in ("BayesISOLA._diagnostics", "BayesISOLA._report"):
        if modname not in sys.modules:
            stub = ModuleType(modname)
            if modname.endswith("_diagnostics"):
                for field in ("plot_adaptive_history", "plot_cmt_summary", "plot_posterior_summary", "plot_station_fit_summary", "plot_station_qc", "plot_uncertainty_summary", "summarize_uncertainty"):
                    setattr(stub, field, lambda *args, **kwargs: None)
            else:
                stub.write_html_report = lambda *args, **kwargs: None
            monkeypatch.setitem(sys.modules, modname, stub)
    spec = importlib.util.spec_from_file_location("BayesISOLA.workflows", ROOT / "workflows.py")
    wf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wf)

    for covariance in ("none", "noise"):
        config = modules.waveform_qc.normalize_waveform_qc({"enabled": True})
        up, minimum = wf._resolve_mouse_policy(True, config, 70.0)
        down, minimum_down = wf._resolve_mouse_policy(True, {**config, "detect_mouse": False}, 70.0)
        assert up and not down and minimum == minimum_down == 70.0
        window = wf.get_waveform_window(10.0, 4.0, max_distance_km=10.0, covariance=covariance,
                                        minimum_pre_event_s=minimum, noise_factor=4.0)
        assert window["t_before_s"] >= 70.0
        assert window["minimum_pre_event_s"] == 70.0
        shorter = wf.get_waveform_window(10.0, 4.0, max_distance_km=10.0, covariance=covariance,
                                         minimum_pre_event_s=20.0, noise_factor=4.0)
        assert shorter["minimum_pre_event_s"] == 20.0
        assert shorter["t_before_s"] <= window["t_before_s"]
