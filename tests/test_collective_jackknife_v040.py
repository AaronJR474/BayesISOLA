"""Offline workflow integration tests with a deterministic synthetic native engine.

The actual run_auto_cmt orchestration, sampling guards, sector selector,
jackknife normal-equation solves, consensus and CSV writer are exercised.
ObsPy response removal, the native GF reader/engine, and covariance construction
are test doubles, not substitutes for an installed Axitra regression.
"""
import copy
import itertools
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_workflow_qc_integration import wf, install_fake_obspy, Time, Client


def _kagan(a, b):
    # Independent test oracle for orientation of tensors with distinct eigenvalues.
    _, u = np.linalg.eigh(a); _, v = np.linalg.eigh(b)
    if np.linalg.det(u)<0: u[:,0]*=-1
    if np.linalg.det(v)<0: v[:,0]*=-1
    return min(np.degrees(np.arccos(np.clip((np.trace(u.T@v@np.diag(s))-1)/2,-1,1)))
               for s in [(1,1,1),(-1,-1,1),(-1,1,-1),(1,-1,-1)])


def _a2mt(a, system='NED'):
    x,y,xy,xz,yz,iso=np.asarray(a).reshape(6)
    ned=np.array([x+iso,y+iso,-x-y+iso,xy,xz,yz])
    return ned if system=='NED' else ned[[2,0,1,4,5,3]]*np.array([1,1,1,1,-1,-1])


def _decompose(mt):
    return dict(Mw=4.+float(np.linalg.norm(mt))*.01,mom=float(np.linalg.norm(mt)),
        dc_perc=95.,clvd_perc=5.,iso_perc=0.,s1=0.,d1=45.,r1=90.,s2=180.,d2=45.,r2=90.)


def test_consensus_groups_and_missing_solutions(wf):
    c = sys.modules['BayesISOLA._jackknife_consensus']
    def table(angles):
        rows=[]
        for i,theta in enumerate(angles):
            if theta is None: vals=np.full(6,np.nan)
            else:
                t=np.radians(theta); r=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1]])
                vals=c.tensor_use(r@np.diag([-1.,0.,1.])@r.T)
            rows.append(dict(station_id=f'S{i}',heldout_rms_whitened_residual=1.,**dict(zip(c.TENSOR_COLUMNS,vals))))
        return pd.DataFrame(rows)
    base=np.diag([-1.,0.,1.]); cfg=c.normalize_consensus()
    for angles,status in [([0,1,2,3,4,5,50,52],'stable'),([0,2,4,6,50,52,54,56],'ambiguous'),([0,1,2,None,None,None,None,None],'insufficient_evidence')]:
        t,p,s,*_=c.collective(table(angles),base,cfg,_kagan)
        assert s.iloc[0].stability_status==status
        n=sum(x is not None for x in angles)
        assert len(p)==n*(n-1)//2
        assert t.loo_consensus_member.sum()==(6 if status=='stable' else 0)
    assert np.isnan(c.angle(np.eye(3),base,_kagan))
    assert wf._normalize_station_jackknife({'consensus_values':{'min_frac':.8}})['consensus_values']['max_kagan_deg']==20
    with pytest.raises(ValueError): wf._normalize_station_jackknife({'max_omit':2})


class Trace:
    def __init__(self, data, rate):
        self.data=np.array(data,float); self.stats=SimpleNamespace(sampling_rate=rate,delta=1/rate)
class Stream(list):
    def copy(self): return copy.deepcopy(self)
    def interpolate(self, rate, **kw):
        for tr in self:
            old=np.arange(len(tr.data))/tr.stats.sampling_rate
            tr.data=np.interp(np.arange(int(old[-1]*rate)+1)/rate,old,tr.data)
            tr.stats.sampling_rate=rate; tr.stats.delta=1/rate
    def filter(self,*a,**kw): return self


def _setup_native(wf,monkeypatch,tmp_path,*,bad_waveform=False,broken_cache=False):
    """Construct 8 active and 4 reserves; two residual outliers are orthogonal to G."""
    pkg=sys.modules['BayesISOLA']; rng=np.random.default_rng(42); npts=12
    rows=[]; designs={}; obs={}; rates={}; bad_id='NZ.S01.10'
    a=np.array([1.,-1.,.15,.06,.02])
    for sector in range(4):
        for rank in range(3):
            sid=f'NZ.S{sector}{rank}.10'; prefix='LH' if rank==0 and sector==0 else 'HH'
            # Equal channel priorities within each sector except LH, which is ranked
            # by quality first below so that a mixed-rate active network is exercised.
            rows.append(dict(network='NZ',station=f'S{sector}{rank}',location='10',channel_prefix=prefix,
                station_lat=-42.+sector*.1,station_lon=173.+rank*.1,distance_km=20+10*rank+sector,
                azimuth_deg=sector*90.+rank*3.,qc_components=3, qc_mouse_components=3,
                native_sampling_rate_hz=1. if prefix=='LH' else 100.))
            rates[sid]=1. if prefix=='LH' else 100.
            g=rng.normal(size=(3*npts,5)); designs[sid]=[g,rng.normal(size=g.shape)]
            e=rng.normal(size=3*npts); e-=g@np.linalg.lstsq(g,e,rcond=None)[0]; e/=np.linalg.norm(e)
            amp=20. if sid in ('NZ.S01.10','NZ.S10.10') else .1+rank*.015+sector*.002
            d=g@a+amp*e; obs[sid]=np.stack([d*.7+rng.normal(size=len(d)),d,d*.5+rng.normal(size=len(d))],axis=1)
    table=pd.DataFrame(rows); calls=[]
    # Test actual acquisition retries separately. Here use a deterministic acquired table.
    def acquisition(*args,**kw):
        t=table.copy()
        for drop in kw.get('drop_stations') or (): t=t.loc[~wf._station_drop_mask(t,drop)]
        return pd.DataFrame([{'event_id':'synthetic'}]),t,pd.DataFrame([{'status':'downloaded'}]),{}
    monkeypatch.setattr(wf,'get_mseed_stationxml',acquisition)
    monkeypatch.setattr(wf,'get_waveform_window',lambda *a,**kw:dict(t_before_s=1000,t_after_s=1000))
    def crust(path,**kw): Path(path).write_text('synthetic crust'); return path,None,None
    monkeypatch.setattr(wf,'_prepare_crust_file',crust)
    monkeypatch.setattr(wf,'write_network_file',lambda t,path:Path(path).write_text('synthetic network'))
    class Inputs:
        def __init__(self,outdir):
            self.green_dir=Path(outdir)/'green';self.green_dir.mkdir(exist_ok=True);self.logtext={};self.models={'':0};self.rupture_length=0
        def set_event_info(self,**kw): self.event=dict(t=kw['t'],lat=kw['lat'],lon=kw['lon'],depth=kw['depth']*1000)
        def set_source_time_function(self,*a): pass
        def read_network_coordinates(self,*a,**kw): self.stations=[{}]
        def read_crust(self,*a): pass
        def create_station_index(self): self.stations_index={wf._native_station_id(s):s for s in self.stations}
        def write_stations(self): self.nr=len(self.stations);self.models={'':self.nr}
        def log(self,*a,**kw): pass
        def detect_mouse(self,*a,**kw): pass
    def load(inputs,stations,**kw):
        inputs.stations=[];inputs.data_raw=[]
        for row in stations.sort_values('distance_km').itertuples():
            sid=f'{row.network}.{row.station}.{row.location}'
            st=dict(network=row.network,code=row.station,location=row.location,dist=row.distance_km*1000,az=row.azimuth_deg,model='',**{'use'+c:True for c in 'ZNE'},**{'weight'+c:1. for c in 'ZNE'})
            inputs.stations.append(st);inputs.data_raw.append(Stream(Trace(np.arange(100),rates[sid]) for _ in 'ZNE'))
        inputs.write_stations();inputs.create_station_index()
        return stations.copy(),pd.DataFrame([dict(station_id=wf._native_station_id(st),status='loaded',reason='') for st in inputs.stations])
    monkeypatch.setattr(wf,'load_streams_local',load)
    def grid(inputs,**kw):
        return SimpleNamespace(grid=[dict(id=str(i).zfill(4),x=0.,y=0.,z=8000.+1000*i,lat=-42.,lon=173.,err=False) for i in range(2)],radius=0.,step_x=1000.,step_z=1000.,depth_min=8000.,depth_max=9000.)
    class Data:
        def __init__(self,inputs,grid,**kw):
            self.d=inputs;self.grid=grid;self.data=[];self.noise=[];self.logtext=inputs.logtext;self.npts_slice=npts;self.npts_elemse=16;self.shifts=[-1.,0.,1.]
            self.invert_displacement=False;self.use_precalculated_Green=kw.get('use_precalculated_Green','auto')
            self.s_velocity=kw.get('s_velocity',3000.);self.fmax=0.
            if kw.get('set_parameters',True):
                self.set_parameters(kw['fmax'],kw['fmin'],min_depth=kw.get('min_depth',1000.))
        def set_parameters(self,fmax,fmin=0.,wavelengths=5,min_depth=1000.,log=True):
            # Native API contract: parameters are assigned before sampling/grid/GFs.
            for st in self.d.stations:
                st['fmin']=fmin
                st['fmax']=min(fmax,wavelengths*self.s_velocity/np.hypot(st['dist'],self.d.event['depth']))
            self.fmax=max(st['fmax'] for st in self.d.stations)
            rr=[float(st[0].stats.sampling_rate) for st in self.d.data_raw]
            self.max_samprate=min(rr); self.samprate=self.max_samprate/max(1,int(self.max_samprate/(8*self.fmax)))
            self.components=sum(bool(s.get('use'+c)) for s in self.d.stations for c in 'ZNE')
            self.min_depth_argument=min_depth
            self.set_Greens_parameters()
        def set_time_window(self): pass
        def set_Greens_parameters(self):
            self.freq=9;self.tl=16/self.samprate;self.xl=max(s['dist'] for s in self.d.stations)*20
        def correct_data(self): self.d.data_are_corrected=True
        def trim_filter_data(self,noise_slice):
            if noise_slice:
                for st,raw in zip(self.d.stations,self.d.data_raw):
                    sid=wf._native_station_id(st)
                    if bad_waveform and sid==bad_id: raise ValueError('synthetic short waveform')
                    step=int(raw[0].stats.sampling_rate/self.samprate/2)
                    # Emulate the legacy zero-step failure if preflight is bypassed.
                    self.noise.append(Stream(Trace(np.arange(int(1000*raw[0].stats.sampling_rate))[::step],2*self.samprate) for _ in 'ZNE'))
            self.data=list(self.d.data_raw)
        def decimate_shift(self):
            self.data_shifts=[];self.d_shifts=[]
            for k in range(3):
                streams=[]; used=[]
                for st in self.d.stations:
                    v=obs[wf._native_station_id(st)][:,k]
                    streams.append(Stream(Trace(v[j*npts:(j+1)*npts],self.samprate) for j in range(3)))
                    used.extend(v[j*npts:(j+1)*npts] for j,c in enumerate('ZNE') if st['use'+c])
                self.data_shifts.append(streams);self.d_shifts.append(np.concatenate(used).reshape(-1,1))
        def calculate_or_verify_Green(self):
            calls.append(tuple(wf._native_station_id(s) for s in self.d.stations))
            if broken_cache and len(calls)==1:return None
            for gp in self.grid.grid:
                (self.d.green_dir/f'elemse{gp["id"]}.dat').write_bytes(b'\0'*(self.d.nr*6*self.npts_elemse*24))
            return True
    class Cov:
        def __init__(self,data): self.factorized_noise=False; self.has_covariance=False;self.data=data
        def covariance_matrix_noise(self,**kw):
            self.factorized_noise=self.has_covariance=True;self.LT=[1.+.01*i for i in range(self.data.d.nr)];self.LT3=[]
    def whiten(x,factors,stations,npts):
        x=np.array(x,copy=True);offset=0
        for i,st in enumerate(stations):
            n=sum(bool(st['use'+c]) for c in 'ZNE')*npts
            x[offset:offset+n]*=factors['LT'][i];offset+=n
        assert offset==len(x)
        return x
    def design(sol,data,gp):
        return np.vstack([designs[wf._native_station_id(st)][int(gp['id'])][j*npts:(j+1)*npts] for st in sol.inp.stations for j,c in enumerate('ZNE') if st['use'+c]])
    def resolve(data,cova,**kw):
        sol=SimpleNamespace(inp=data.d,event=data.d.event,grid=data.grid.grid,g=data.grid,deviatoric=True)
        blocks=wf._jackknife_station_blocks(data.d.stations,npts)
        factors={'LT':cova.LT,'LT3':cova.LT3} if cova.factorized_noise else None
        D=np.column_stack([d.reshape(-1) for d in data.d_shifts]);D=whiten(D,factors,data.d.stations,npts) if factors else D
        for gp in sol.grid:
            G=design(sol,data,gp);G=whiten(G,factors,data.d.stations,npts) if factors else G
            x=np.linalg.lstsq(G,D,rcond=None)[0];mis=np.sum((D-G@x)**2,axis=0);vr=1-mis/np.sum(D*D,axis=0);k=int(np.argmax(vr))
            gp.update(a=np.r_[x[:,k],0.].reshape(6,1),shift_idx=k,shift=data.shifts[k],VR=vr[k],CN=np.linalg.cond(G),misfit=mis[k])
            if getattr(data,'_store_station_normal_equations',False):
                gp.update(_station_normal_indices=np.array([b['station_index'] for b in blocks]),_station_GtG=np.stack([G[b['slice']].T@G[b['slice']] for b in blocks]),_station_Gtd=np.stack([G[b['slice']].T@D[b['slice']] for b in blocks]))
        sol.centroid=max(sol.grid,key=lambda p:p['VR']);sol.mt_decomp=_decompose(_a2mt(sol.centroid['a']));return sol
    for name,obj in [('load_data',Inputs),('grid',grid),('process_data',Data),('covariance_matrix',Cov),('resolve_MT',resolve)]:monkeypatch.setattr(pkg,name,obj,raising=False)
    for name,attrs in [('MT_comps',dict(a2mt=_a2mt,decompose=_decompose)),('kagan',dict(kagan_angle_mt=_kagan)),('inverse_problem',dict(whiten_covariance_array=whiten))]:
        mod=types.ModuleType('BayesISOLA.'+name);mod.__dict__.update(attrs);monkeypatch.setitem(sys.modules,mod.__name__,mod)
    monkeypatch.setattr(wf,'_jackknife_design_matrix',design)
    monkeypatch.setattr(wf,'_build_results',lambda sol,**kw:dict(centroid=pd.DataFrame([wf.extract_centroid_location(sol)]),summary=pd.DataFrame([{'variance_reduction':sol.centroid['VR']}]),station_fit=pd.DataFrame(),posterior_diagnostics=pd.DataFrame([{}]),grid_edge_report=pd.DataFrame([kw['grid_edge_report']])))
    # Time objects here are simple numeric values; the centroid export uses datetime.
    monkeypatch.setattr(wf,'extract_centroid_location',lambda sol:{'centroid_depth_km':sol.centroid['z']/1000})
    return table,calls,designs,obs


@pytest.mark.parametrize('reserve,covariance,drop,bad,broken',[
    (False,'none',None,False,False), (True,'none',None,False,False),
    (True,'noise',None,False,False), (False,'noise',None,True,False),
    (True,'noise',{'before':('NZ.S01.10',)},False,False),
    (True,'none',{'after':('NZ.S01.10',)},False,True),
])
def test_run_auto_cmt_offline_matrix(wf,monkeypatch,tmp_path,reserve,covariance,drop,bad,broken):
    table,calls,designs,obs=_setup_native(wf,monkeypatch,tmp_path,bad_waveform=bad,broken_cache=broken)
    run=wf.run_auto_cmt('synthetic',0.,173.,-42.,8.,4.7,output_dir=tmp_path,
        max_radius_km=300.,freqmin=.04,freqmax=.08,channels=('HH?','LH?'),channel_priority=('LH','HH'),
        azimuth_control=dict(azimuth_selection=True,azimuth_min_sectors=2,azimuth_max_stations_per_sector=2,minimum_stations=4),
        azimuth_selection_after_qc=True,channel_fallback=True,waveform_qc=False,detect_mouse=False,
        station_jackknife={'jackknife_min_stations':4,'reserve_station_gf':reserve},drop_stations=drop,
        covariance=covariance,deviatoric=True,plot=False,plot_preset='none',show=False,html_output=False,write_report=False)
    selected=run['station_selection'];active=set(selected.loc[selected.active_in_inversion,'station_id']);gf=set(selected.loc[selected.gf_available,'station_id'])
    assert active==set(run['results']['station_jackknife'].station_id)
    assert (len(gf)>len(active))==reserve
    assert len(calls)==(2 if broken else 1)
    if bad: assert 'NZ.S01.10' not in gf and 'processing_excluded' in set(run['load_log'].status)
    if drop and 'after' in drop: assert len(active)==7
    if drop and 'before' in drop: assert len(active)==8
    if covariance=='noise':assert run['data']._noise_sampling_adjustments
    for key in ('station_jackknife','jackknife_pairwise','jackknife_summary','jackknife_combinations'):
        assert (tmp_path/'results'/f'{key}.csv').is_file()
    assert len(run['results']['jackknife_pairwise'])==len(active)*(len(active)-1)//2
    assert run['results']['jackknife_summary'].iloc[0].consensus_exists
    if not drop and not bad:
        combinations=run['results']['jackknife_combinations']; assert len(combinations)>0
        assert ((combinations.analysis_type=='substitution')&combinations.solution_computed).any()==reserve
        assert ((combinations.analysis_type=='omission')&combinations.omitted_stations.str.contains(',')).any()
        # Compare every computed candidate directly against a fresh least-squares
        # calculation on the precise candidate receiver set at every cell/shift.
        for row in combinations.loc[combinations.solution_computed].itertuples():
            ids=sorted((active-set(row.omitted_stations.split(',')))|set(filter(None,row.replacement_stations.split(','))))
            factors={wf._native_station_id(s):1.+.01*i if covariance=='noise' else 1. for i,s in enumerate(run['inputs'].stations)}
            D=np.vstack([obs[s]*factors[s] for s in ids]);best=-np.inf
            for j in range(2):
                G=np.vstack([designs[s][j]*factors[s] for s in ids]);x=np.linalg.lstsq(G,D,rcond=None)[0]
                best=max(best,float(np.max(1-np.sum((D-G@x)**2,axis=0)/np.sum(D*D,axis=0))))
            assert row.VR==pytest.approx(best,abs=1e-10)
    assert not any('_station_GtG' in gp for gp in run['solution'].grid)


def test_transient_fdsn_discovery_and_waveforms(wf,monkeypatch,tmp_path):
    install_fake_obspy(monkeypatch)
    monkeypatch.setattr(wf,'_raw_inputs_match_request',lambda *a,**kw:(True,'test'))
    monkeypatch.setattr(wf,'_compute_arrivals',lambda *a,**kw:(20.,50.))
    monkeypatch.setattr(wf,'get_waveform_window',lambda *a,**kw:dict(t_before_s=100.,t_after_s=200.))
    monkeypatch.setattr(wf,'assess_waveform_quality',lambda *a,**kw:dict(qc_passed=True,qc_reason='',qc_components=3))
    class FDSNBadGatewayException(Exception):pass
    class Flaky(Client):
        nmeta=0;nwave=0
        def get_stations(self,**kw):
            if kw.get('level')=='channel':
                self.nmeta+=1
                if self.nmeta==1:raise FDSNBadGatewayException('502')
            return super().get_stations(**kw)
        def get_waveforms(self,**kw):
            self.nwave+=1
            if self.nwave==1:raise TimeoutError('timeout')
            return super().get_waveforms(**kw)
    c=Flaky()
    _,stations,logs,_=wf.get_mseed_stationxml('test',Time(0),173.,-42.7,15.,magnitude=5.,output_dir=tmp_path,client=c,max_radius_km=250.,channels=('HH?',),channel_priority=('HH',),waveform_qc=False,wait_for_realtime_data=False,max_download_attempts=3,download_retry_wait_s=0,download_workers=1)
    assert c.nmeta==2 and c.nwave==2 and len(stations)==1
    assert {'metadata_retry','download_retry','downloaded'}<=set(logs.status)
    assert wf._sampling_screen([1,1,1],.08)[0] and not wf._sampling_screen([.1],.08)[0]


def test_disabled_jackknife_and_legacy_defaults(wf,monkeypatch,tmp_path):
    """Old mapping works; disabling diagnostics removes stale optional CSVs."""
    _setup_native(wf,monkeypatch,tmp_path)
    options=dict(output_dir=tmp_path,max_radius_km=300.,freqmin=.04,freqmax=.08,
        channels=('HH?','LH?'),channel_priority=('LH','HH'),
        azimuth_control=dict(azimuth_selection=True,azimuth_min_sectors=2,
            azimuth_max_stations_per_sector=2,minimum_stations=4),
        waveform_qc=False,detect_mouse=False,covariance='none',deviatoric=True,
        plot=False,plot_preset='none',show=False,html_output=False,write_report=False)
    args=('synthetic',0.,173.,-42.,8.,4.7)
    a=wf.run_auto_cmt(*args,station_jackknife={'jackknife_min_stations':4},**options)
    b=wf.run_auto_cmt(*args,station_jackknife={'jackknife_min_stations':4,'reserve_station_gf':True,
        'consensus_values':{'min_frac':.75}},**options)
    assert a['results']['summary'].equals(b['results']['summary'])
    assert set(a['results']['station_jackknife'].station_id)==set(b['results']['station_jackknife'].station_id)
    assert b['station_jackknife']['consensus_values']['min_frac']==.75
    c=wf.run_auto_cmt(*args,station_jackknife=False,**options)
    for name in ('station_jackknife','jackknife_pairwise','jackknife_summary','jackknife_combinations'):
        assert c['results'][name] is None and not (tmp_path/'results'/f'{name}.csv').exists()


def test_strict_cache_rejects_missing_payload(wf,tmp_path):
    """True means strict reuse, never a hidden recomputation."""
    data=SimpleNamespace(d=SimpleNamespace(green_dir=tmp_path,stations=[{'model':''}]),
        grid=SimpleNamespace(grid=[dict(id='0000',err=False)]),npts_elemse=16,
        calculate_or_verify_Green=lambda:pytest.fail('Strict mode regenerated'))
    with pytest.raises(RuntimeError,match='Incomplete Axitra payload'):
        wf._validate_or_repair_axitra(data,True)


def test_retry_classification_and_budget(wf,monkeypatch):
    class FDSNBadGatewayException(Exception): pass
    class FDSNNoDataException(Exception): pass
    assert wf._is_retryable_download_error(FDSNBadGatewayException('gateway'))
    assert wf._is_retryable_download_error(TimeoutError('read timeout'))
    assert not wf._is_retryable_download_error(FDSNNoDataException('204'))
    attempts=[]; delays=[]
    def failure():
        attempts.append(1);raise FDSNBadGatewayException('502')
    monkeypatch.setattr(wf.time,'sleep',delays.append)
    with pytest.raises(FDSNBadGatewayException):wf._fdsn_retry(failure,attempts=3,wait_s=0)
    assert len(attempts)==3 and delays==[0,0]


def test_noncommensurate_sampling_harmonization(wf):
    inputs=SimpleNamespace(data_raw=[Stream([Trace(np.arange(100),r) for _ in 'ZNE']) for r in (1.3,2.7)])
    wf._harmonize_native_sampling(inputs,.08)
    assert all(np.isclose(st[0].stats.sampling_rate,1.3) for st in inputs.data_raw)
    assert len(inputs.data_deltas)==1
