"""Regression tests for the public frequency controls using the offline engine.

Real Axitra/ObsPy execution is a separate installed-package regression.
"""
import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_collective_jackknife_v040 import wf, _setup_native


def _options(path):
    return dict(output_dir=path, max_radius_km=500., freqmin=.04, freqmax=.08,
                channels=('HH?', 'LH?'), channel_priority=('LH', 'HH'),
                azimuth_control=dict(azimuth_selection=True, azimuth_min_sectors=2,
                    azimuth_max_stations_per_sector=2, minimum_stations=4),
                waveform_qc=False, detect_mouse=False, covariance='noise',
                deviatoric=True, plot=False, plot_preset='none', show=False,
                html_output=False, write_report=False, station_jackknife={
                    'jackknife_min_stations': 4, 'reserve_station_gf': True})


ARGS = ('synthetic', 0., 173., -42., 8., 4.7)


@pytest.mark.parametrize('wavelengths,velocity', [(5,3000.), (10,3000.), (None,3000.), (5,2000.), (None,4500.)])
def test_frequency_policy_full_workflow(wf, monkeypatch, tmp_path, wavelengths, velocity):
    table, calls, *_ = _setup_native(wf, monkeypatch, tmp_path)
    # Exercise both distance-limited and empty bands; reserve eligibility is
    # recomputed from the surviving candidate pool, not just the active set.
    table.loc[table.station.eq('S00'), 'distance_km'] = 250.
    table.loc[table.station.eq('S12'), 'distance_km'] = 400.
    run = wf.run_auto_cmt(*ARGS, **_options(tmp_path), wavelengths=wavelengths, s_velocity=velocity)
    audit = run['station_selection'].set_index('station_id')
    disk = pd.read_csv(tmp_path/'metadata'/'station_selection.csv').set_index('station_id')
    assert run['frequency_settings'] == dict(freqmin=.04,freqmax=.08,wavelengths=wavelengths,s_velocity=velocity)
    for row in table.itertuples():
        sid = f'{row.network}.{row.station}.{row.location}'
        upper = .08 if wavelengths is None else min(.08,wavelengths*velocity/math.hypot(row.distance_km*1000,8000))
        assert audit.loc[sid,'effective_fmax_hz'] == pytest.approx(upper)
        assert disk.loc[sid,'effective_fmax_hz'] == pytest.approx(upper)
        assert audit.loc[sid,'effective_fmin_hz'] == .04
        if upper <= .04:
            assert audit.loc[sid,'selection_status'] == 'frequency_excluded'
            assert not audit.loc[sid,'gf_available'] and not audit.loc[sid,'reserve_eligible']
        else:
            assert audit.loc[sid,'gf_available']
    for st in run['inputs'].stations:
        sid=wf._native_station_id(st)
        assert st['fmin']==.04 and st['fmax']==pytest.approx(audit.loc[sid,'effective_fmax_hz'])
    assert run['data'].s_velocity == velocity
    assert len(calls)==1
    active=set(audit.index[audit.active_in_inversion])
    assert active==set(run['results']['station_jackknife'].station_id)
    assert len(run['results']['jackknife_pairwise'])==len(active)*(len(active)-1)//2
    assert run['results']['jackknife_combinations'] is not None


def test_omitted_defaults_match_explicit_defaults(wf,monkeypatch,tmp_path):
    table, *_ = _setup_native(wf,monkeypatch,tmp_path)
    table.loc[table.station.eq('S00'),'distance_km']=250.
    a=wf.run_auto_cmt(*ARGS,**_options(tmp_path/'implicit'))
    b=wf.run_auto_cmt(*ARGS,**_options(tmp_path/'explicit'),wavelengths=5,s_velocity=3000.)
    assert a['frequency_settings']==b['frequency_settings']
    pd.testing.assert_frame_equal(a['results']['summary'],b['results']['summary'])
    pd.testing.assert_frame_equal(a['results']['station_jackknife'],b['results']['station_jackknife'])
    assert a['data'].min_depth_argument == b['data'].min_depth_argument


@pytest.mark.parametrize('invalid', [dict(wavelengths=0),dict(wavelengths=-1),dict(wavelengths=float('inf')),
    dict(wavelengths=True),dict(wavelengths=float('nan')),dict(s_velocity=0),dict(s_velocity=None),
    dict(s_velocity=-3000),dict(s_velocity=float('nan')),dict(s_velocity=False),
    dict(freqmax=float('nan')),dict(freqmin=.08)])
def test_invalid_frequency_controls_fail_before_acquisition(wf,monkeypatch,tmp_path,invalid):
    monkeypatch.setattr(wf,'get_mseed_stationxml',lambda *a,**k:pytest.fail('acquisition started'))
    with pytest.raises(ValueError):
        wf.run_auto_cmt(*ARGS,**(_options(tmp_path)|invalid))
    assert not (tmp_path/'raw').exists()


def test_all_empty_bands_are_reported_before_gfs(wf,monkeypatch,tmp_path):
    _, calls,*_=_setup_native(wf,monkeypatch,tmp_path)
    with pytest.raises(ValueError,match='No stations have a valid effective frequency band'):
        wf.run_auto_cmt(*ARGS,**_options(tmp_path),wavelengths=.01)
    assert not calls
    audit=pd.read_csv(tmp_path/'metadata'/'station_selection.csv')
    assert set(audit.selection_status)=={'frequency_excluded'}
    assert not audit.reserve_eligible.any()


@pytest.mark.parametrize('wavelengths,velocity', [(None,2500.),(7,2200.)])
def test_frequency_options_propagate_through_expansion_and_refinement(wf,monkeypatch,tmp_path,wavelengths,velocity):
    table,calls,*_=_setup_native(wf,monkeypatch,tmp_path)
    table.loc[table.station.eq('S00'),'distance_km']=250.
    engine=sys.modules['BayesISOLA'].process_data
    native=engine.set_parameters
    settings=[]
    def record(data,*args,**kw):
        native(data,*args,**kw)
        settings.append((kw['wavelengths'],data.s_velocity,kw['min_depth'],
            tuple((wf._native_station_id(st),st['fmin'],st['fmax']) for st in data.d.stations)))
    monkeypatch.setattr(engine,'set_parameters',record)
    orig_edge=wf.diagnose_grid_edge
    def edge(*args,**kw):
        result=orig_edge(*args,**kw)
        result['centroid_on_active_spatial_boundary']=len(calls)==1
        return result
    monkeypatch.setattr(wf,'diagnose_grid_edge',edge)
    proposal=dict(apply=True,grid_radius_km=0.,grid_min_depth_km=6.,grid_max_depth_km=10.,
        step_x_km=1.,step_z_km=1.,max_grid_points_required=10,reason='test',estimated_grid_points=10)
    monkeypatch.setattr(wf,'compute_grid_expansion',lambda *a,**k:proposal)
    monkeypatch.setattr(wf,'compute_grid_refinement',lambda *a,**k:proposal|{'grid_min_depth_km':7.})
    monkeypatch.setattr(wf,'_resolve_uncertainty_variance_scale',lambda *a,**k:(1.,{}))
    monkeypatch.setattr(wf,'build_posterior_cells',lambda *a,**k:None)
    monkeypatch.setattr(wf,'compute_posterior_diagnostics',lambda *a,**k:{})
    run=wf.run_auto_cmt(*ARGS,**_options(tmp_path),wavelengths=wavelengths,s_velocity=velocity,
        adaptive_grid_search={'adaptive_grid':True,'adaptive_max_expansions':1,'adaptive_max_refinements':1,
        'adaptive_max_total_reruns':2,'adaptive_refine_factor':.5})
    assert list(run['adaptive_history'].stage_type)==['initial','expansion','refinement']
    assert len(calls)==len(settings)==3
    assert [r[2] for r in settings][1:]==[6000.,7000.]
    assert all(r[0]==(math.inf if wavelengths is None else wavelengths) and r[1]==velocity for r in settings)
    assert settings[0][3]==settings[1][3]==settings[2][3]
    assert run['results']['jackknife_summary'] is not None


@pytest.mark.parametrize('reserve', [False, True])
def test_relaxed_cap_matches_disabled_when_no_receiver_is_limited(wf,monkeypatch,tmp_path,reserve):
    table,*_=_setup_native(wf,monkeypatch,tmp_path)
    table.loc[table.station.eq('S00'),'distance_km']=250.
    table.loc[table.station.eq('S12'),'distance_km']=350.
    options=_options(tmp_path)
    options['station_jackknife']['reserve_station_gf']=reserve
    a=wf.run_auto_cmt(*ARGS,**(options|{'output_dir':tmp_path/'relaxed'}),wavelengths=10)
    b=wf.run_auto_cmt(*ARGS,**(options|{'output_dir':tmp_path/'disabled'}),wavelengths=None)
    assert all(st['fmax']==.08 for st in a['inputs'].stations+b['inputs'].stations)
    assert a['data'].samprate == b['data'].samprate
    assert a['data'].min_depth_argument == b['data'].min_depth_argument
    pd.testing.assert_frame_equal(a['results']['summary'],b['results']['summary'])
    pd.testing.assert_frame_equal(a['results']['station_jackknife'],b['results']['station_jackknife'])
    pd.testing.assert_frame_equal(a['results']['jackknife_combinations'],b['results']['jackknife_combinations'])
