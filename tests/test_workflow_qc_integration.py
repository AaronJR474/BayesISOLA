"""No-network regression tests for QC-aware fallback and sector ranking.

Use source stubs for ObsPy/FDSN if ObsPy isn't installed. These validate
BayesISOLA's control flow; they are not a substitute for a GeoNet waveform test.
"""
import importlib.util
import pickle
import sys
import types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def wf(monkeypatch):
    pkg = types.ModuleType('BayesISOLA'); pkg.__path__ = [str(ROOT/'BayesISOLA')]
    monkeypatch.setitem(sys.modules,'BayesISOLA',pkg)
    diagnostics = types.ModuleType('BayesISOLA._diagnostics')
    for name in ('plot_adaptive_history','plot_cmt_summary','plot_posterior_summary','plot_station_fit_summary','plot_station_qc','plot_uncertainty_summary','summarize_uncertainty'):
        setattr(diagnostics,name,lambda *args,**kwargs:None)
    reports = types.ModuleType('BayesISOLA._report'); reports.write_html_report=lambda *args,**kwargs:None
    monkeypatch.setitem(sys.modules,'BayesISOLA._diagnostics',diagnostics)
    monkeypatch.setitem(sys.modules,'BayesISOLA._report',reports)
    for name in ('waveform_qc','workflows'):
        spec = importlib.util.spec_from_file_location('BayesISOLA.'+name,ROOT/'BayesISOLA'/(name+'.py'))
        module=importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules,'BayesISOLA.'+name,module)
        spec.loader.exec_module(module)
    return sys.modules['BayesISOLA.workflows']


def test_global_exclusion_list_and_ambiguous_station(wf):
    tbl=pd.DataFrame([{'network':'NZ','station':'AAA','location':'10','distance_km':20,'azimuth_deg':3,'channel_prefix':'HH'},
                      {'network':'NZ','station':'BBB','location':'10','distance_km':30,'azimuth_deg':6,'channel_prefix':'HN'}])
    config=wf._normalize_azimuth_control(False)
    kept, audit=wf._apply_station_controls(tbl,drop_stations=('NZ.UNAVAILABLE','NZ.AAA.10'),
        azimuth_config=config,channel_priority=('HH','HN'),channels=('HH?','HN?'),
        magnitude=7.8,event_lat=-42.7,event_lon=173.0)
    assert list(kept['station'])==['BBB']
    assert (audit.loc[audit['station']=='AAA','selection_status']=='manual_drop').all()
    two_locs=pd.concat([tbl, tbl.loc[:0].assign(location='20')],ignore_index=True)
    assert wf._station_drop_mask(two_locs,'NZ.AAA').sum()==2
    ambig=pd.concat([tbl, tbl.loc[:0].assign(network='IU')],ignore_index=True)
    with pytest.raises(ValueError,match='ambiguous'):
        wf._station_drop_mask(ambig,'AAA')


def test_azimuth_rank_snr_on_off(wf):
    tbl=pd.DataFrame([{'network':'NZ','station':sta,'location':'10','distance_km':dist,
        'azimuth_deg':10,'channel_prefix':'HH','qc_components':3,'qc_snr_db':snr}
        for sta,dist,snr in [('A',20,1),('B',30,18),('C',40,9)]])
    opts=dict(azimuth_config=wf._normalize_azimuth_control({'azimuth_selection':True,'azimuth_min_sectors':1,'azimuth_max_stations_per_sector':2,'minimum_stations':2}),
        drop_stations=None,channel_priority=('HH',),channels=('HH?',),magnitude=7.8,event_lat=-42,event_lon=173,
        azimuth_selection_after_qc=True)
    off,_=wf._apply_station_controls(tbl,waveform_qc={'snr':False},**opts)
    on,_=wf._apply_station_controls(tbl,waveform_qc={'snr':True},**opts)
    assert set(off['station'])=={'A','B'}
    assert set(on['station'])=={'B','C'}


class Time:
    def __init__(self,t): self.t=float(t.t if isinstance(t,Time) else t)
    def __add__(self,s): return Time(self.t+float(s))
    def __sub__(self,other): return self.t-other.t if isinstance(other,Time) else Time(self.t-float(other))
    def __str__(self): return str(self.t)
    __repr__=__str__
    @classmethod
    def now(cls):return Time(999999)

class Trace:
    def __init__(self,ch,location,network='NZ',station='AAA'):
        self.data=np.arange(30000,dtype=float)
        self.stats=SimpleNamespace(network=network,station=station,location=location,channel=ch,
            starttime=Time(-100),endtime=Time(199.99),sampling_rate=100.0)

class Stream(list):
    def select(self,**kwargs):
        return Stream(x for x in self if all(getattr(x.stats,k)==v for k,v in kwargs.items()))
    def get_gaps(self): return []
    def merge(self, method=0): return self
    def write(self,name,format):
        with open(name,'wb') as f:pickle.dump(list(self),f)

class Inventory(list):
    def write(self,name,format): Path(name).write_text('mock stationxml')

class Channel:
    def __init__(self,code,location):
        self.code=code;self.location_code=location;self.sample_rate=100.0
        self.depth=0.;self.latitude=-42.5;self.longitude=173.;self.elevation=42.
class Station(list):
    def __init__(self):
        self.code='AAA';self.latitude=-42.5;self.longitude=173.;self.elevation=42.
        self.channels=[Channel(pref+suf,loc) for pref,loc in [('HH','10'),('HN','20')] for suf in 'ZNE']
class Network(list):
    def __init__(self):self.code='NZ'; super().__init__([Station()])

class Client:
    def __init__(self): self.calls=[]
    def get_stations(self,**kwargs):
        if kwargs.get('level')=='channel':return Inventory([Network()])
        return Inventory()
    def get_waveforms(self,**kwargs):
        self.calls.append((kwargs['location'],kwargs['channel']))
        return Stream([Trace(code, kwargs['location']) for code in kwargs['channel'].split(',')])


def install_fake_obspy(monkeypatch):
    obspy=types.ModuleType('obspy')
    obspy.UTCDateTime=Time
    obspy.read=lambda name, format=None:Stream(pickle.load(open(name,'rb')))
    obspy.read_inventory=lambda name,format=None:Inventory()
    clients=types.ModuleType('obspy.clients'); fdsn=types.ModuleType('obspy.clients.fdsn');fdsn.Client=Client
    geodetics=types.ModuleType('obspy.geodetics');base=types.ModuleType('obspy.geodetics.base')
    base.gps2dist_azimuth=lambda *args:(31000,17,197)
    base.kilometers2degrees=lambda km:km/111.195
    taup=types.ModuleType('obspy.taup');taup.TauPyModel=lambda model:object()
    for key,mod in [('obspy',obspy),('obspy.clients',clients),('obspy.clients.fdsn',fdsn),('obspy.geodetics',geodetics),('obspy.geodetics.base',base),('obspy.taup',taup)]:
        monkeypatch.setitem(sys.modules,key,mod)


def test_fdsn_cross_location_hh_to_hn_fallback(wf,monkeypatch,tmp_path):
    install_fake_obspy(monkeypatch)
    monkeypatch.setattr(wf,'_raw_inputs_match_request',lambda *args,**kwargs:(True,'test'))
    monkeypatch.setattr(wf,'_compute_arrivals',lambda *args,**kwargs:(20.,50.))
    monkeypatch.setattr(wf,'get_waveform_window',lambda *args,**kwargs:{'t_before_s':100.,'t_after_s':200.})
    seen=[]
    def fake_qc(stream,*,channel_prefix,**kwargs):
        seen.append((channel_prefix,stream[0].stats.location))
        return {'qc_passed':channel_prefix=='HN','qc_reason': 'clipnet' if channel_prefix=='HH' else '',
                'qc_components':3,'qc_snr_db':float('nan'),'qc_clipnet_probability':0.99 if channel_prefix=='HH' else float('nan')}
    monkeypatch.setattr(wf,'assess_waveform_quality',fake_qc)
    client=Client()
    result=wf.get_mseed_stationxml('2016p858000',Time(0),173.,-42.7,15.,magnitude=7.8,
        output_dir=tmp_path,client=client,max_radius_km=250.,channels=('HH?','HN?'),
        channel_priority=('HH','HN'),waveform_qc={'enabled':True,'snr':True},
        channel_fallback=True,drop_stations=['NZ.NOT_PRESENT'],
        wait_for_realtime_data=False,max_download_attempts=1,download_workers=1)
    _, stations, logs, _ = result
    assert seen==[('HH','10'),('HN','20')]
    assert len(stations)==1 and stations.iloc[0]['channel_prefix']=='HN'
    assert stations.iloc[0]['location']=='20'
    assert 'qc_failed' in set(logs.status)
    assert (tmp_path/'raw'/'waveforms'/'NZ.AAA.20.HN.mseed').exists()
    assert (tmp_path/'metadata'/'download_log.csv').exists()


def test_local_fallback_when_both_channel_files_are_present(wf,monkeypatch,tmp_path):
    install_fake_obspy(monkeypatch)
    monkeypatch.setattr(wf,'assess_waveform_quality',lambda st,*,channel_prefix,**kw: {
        'qc_passed':channel_prefix=='HN', 'qc_reason':'clipnet' if channel_prefix=='HH' else '',
        'qc_components':3,'qc_snr_db':float('nan')})
    rows=[]
    for prefix,location in [('HH','10'),('HN','20')]:
        path=tmp_path/f'{prefix}.mseed'; xml=tmp_path/f'{prefix}.xml'
        Stream([Trace(prefix+c,location) for c in 'ZNE']).write(str(path),format='MSEED')
        xml.write_text('fake')
        rows.append(dict(network='NZ',station='AAA',location=location,
            channel_prefix=prefix,distance_km=31.,azimuth_deg=11.,
            station_lat=-42.5,station_lon=173.,waveform_path=str(path),
            stationxml_path=str(xml),selected_channels=','.join(prefix+c for c in 'ZNE'),
            p_arrival_s=20.))
    stations,reports=wf._qc_local_station_candidates(pd.DataFrame(rows),qc_config={'enabled':True,'snr':False},
        channel_fallback=True,channel_priority=('HH','HN'),channels=('HH?','HN?'),
        magnitude=7.8,event_lat=-42.7,event_lon=173.0,event_depth_km=15.,origin_time=Time(0),
        taup_model='iasp91',freqmin=.02,freqmax=.05)
    assert len(stations)==1 and stations.iloc[0]['channel_prefix']=='HN'
    assert reports['status'].tolist()==['qc_failed','qc_passed']


def test_mouse_component_fallback_prefers_hn_over_partially_usable_hh(wf, monkeypatch, tmp_path):
    """An HH family passing ClipNet but losing two MouseTrap components must
    yield to a fully usable HN family, including across FDSN location codes."""
    install_fake_obspy(monkeypatch)
    monkeypatch.setattr(wf, '_raw_inputs_match_request', lambda *a, **kw: (True, 'test'))
    monkeypatch.setattr(wf, '_compute_arrivals', lambda *a, **kw: (20., 50.))
    monkeypatch.setattr(wf, 'get_waveform_window', lambda *a, **kw: {'t_before_s':150.,'t_after_s':250.})
    monkeypatch.setattr(wf, 'assess_waveform_quality', lambda stream, **kw: {
        'qc_passed': True,'qc_reason':'','qc_components':3, 'qc_snr_db':float('nan')})
    monkeypatch.setattr(Stream, 'copy', lambda self: Stream(self))
    fileformats = types.ModuleType('BayesISOLA.fileformats')
    fileformats.attach_xml_paz = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules,'BayesISOLA.fileformats', fileformats)
    calls = []
    def fake_mouse(st, *, waveform_path, **kw):
        pref = 'HH' if '.HH.' in str(waveform_path) else 'HN'
        calls.append(pref)
        count = 1 if pref=='HH' else 3
        return {'qc_mouse_status':'evaluated', 'qc_mouse_components':count,
            'qc_mouse_useZ':True,'qc_mouse_useN':pref=='HN','qc_mouse_useE':pref=='HN',
            'qc_mouse_cached':False}
    monkeypatch.setattr(wf,'cached_mouse_quality',fake_mouse)
    _, stations, logs, _ = wf.get_mseed_stationxml('2016p858000',Time(0),173.,-42.7,15.,
        magnitude=7.8, output_dir=tmp_path, client=Client(), max_radius_km=250.,
        channels=('HH?','HN?'), channel_priority=('HH','HN'), waveform_qc={'enabled':True},
        channel_fallback=True, mouse_upstream=True, wait_for_realtime_data=False,
        max_download_attempts=1,download_workers=1)
    assert calls == ['HH','HN']
    assert stations.iloc[0]['channel_prefix']=='HN'
    assert stations.iloc[0]['qc_mouse_components']==3
    assert (tmp_path/'metadata'/'mouse_qc.csv').exists()
    assert 'qc_mouse_components' in logs


def test_staged_station_drops_preserve_legacy_and_allow_before_replacement(wf):
    """Late exclusions do not silently backfill sectors; early exclusions can."""
    tbl = pd.DataFrame([
        dict(network='NZ', station=s, location='10', distance_km=d,
             azimuth_deg=10., channel_prefix='HH')
        for s, d in [('A', 10.), ('B', 20.), ('C', 30.)]
    ])
    opts = dict(
        azimuth_config=wf._normalize_azimuth_control(dict(
            azimuth_selection=True, azimuth_min_sectors=1,
            azimuth_max_stations_per_sector=2, minimum_stations=1)),
        channel_priority=('HH',), channels=('HH?',),
        magnitude=5.5, event_lat=-42., event_lon=173.,
    )
    assert wf._split_station_drops(None) == ((), ())
    assert wf._split_station_drops('NZ.A.10') == (('NZ.A.10',), ())
    assert wf._split_station_drops(['NZ.A.10']) == (('NZ.A.10',), ())
    assert wf._split_station_drops({'before': ['NZ.A.10'], 'after': None}) == (('NZ.A.10',), ())
    assert wf._split_station_drops({'before': None, 'after': ('NZ.A.10',)}) == ((), ('NZ.A.10',))

    before, after = wf._split_station_drops({'before': ('NZ.A.10',), 'after': None})
    kept_early, audit_early = wf._apply_station_controls(tbl, drop_stations=before,
        after_drop_stations=after, **opts)
    assert set(kept_early.station) == {'B', 'C'}
    assert audit_early.set_index('station').loc['A', 'selection_status'] == 'manual_drop'

    before, after = wf._split_station_drops({'before': None, 'after': ('NZ.A.10',)})
    kept_late, audit_late = wf._apply_station_controls(tbl, drop_stations=before,
        after_drop_stations=after, **opts)
    assert list(kept_late.station) == ['B']
    assert audit_late.set_index('station').loc['A', 'selection_status'] == 'manual_drop_after'
    assert audit_late.set_index('station').loc['C', 'selection_status'] == 'azimuth_excluded'

    legacy, _ = wf._apply_station_controls(tbl, drop_stations=['NZ.A.10'], **opts)
    assert set(legacy.station) == set(kept_early.station)

    with pytest.raises(ValueError, match='After-drop left'):
        wf._apply_station_controls(tbl, drop_stations=None, after_drop_stations=('NZ.A.10',),
            **{**opts, 'azimuth_config': {**opts['azimuth_config'], 'minimum_stations': 2}})


def test_staged_drop_validation_is_strict(wf):
    with pytest.raises(ValueError, match='Unknown drop_stations'):
        wf._split_station_drops({'befor': ('NZ.A.10',)})
    with pytest.raises(TypeError, match='after'):
        wf._split_station_drops({'after': 123})
    with pytest.raises(ValueError, match='invalid or empty'):
        wf._split_station_drops({'before': ('',)})
