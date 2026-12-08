"""Exercise installed numerical kernels with synthetic elementary arrays, no FDSN/Axitra."""
import sys, types, importlib
from types import SimpleNamespace as NS
import numpy as np
import pytest
from test_workflow_qc_integration import wf

@pytest.mark.parametrize('deviatoric',[True,False])
@pytest.mark.parametrize('covmode',['none','component','cross'])
def test_native_conditional_array_oracle(wf,monkeypatch,deviatoric,covmode):
    # Only bypass waveform I/O and ObsPy imports. Native design construction,
    # whitening, invert, coefficient conversion and Kagan are unmodified.
    obspy=types.ModuleType('obspy'); obspy.UTCDateTime=float
    ff=types.ModuleType('BayesISOLA.fileformats')
    for name in ['read_elemse','read_elemse_array','read_elemse_from_files']:
        setattr(ff,name,lambda *a,**k:None)
    monkeypatch.setitem(sys.modules,'obspy',obspy)
    monkeypatch.setitem(sys.modules,'BayesISOLA.fileformats',ff)
    for name in ['inverse_problem','MT_comps','kagan']:
        monkeypatch.delitem(sys.modules,'BayesISOLA.'+name,raising=False)
    inv=importlib.import_module('BayesISOLA.inverse_problem')
    mtc=importlib.import_module('BayesISOLA.MT_comps')
    rng=np.random.default_rng(381); nr=10;npts=12;ne=5 if deviatoric else 6;ns=4
    stations=[]
    for r in range(nr):
        # Include an inactive receiver in the middle of the native ordering.
        use=[r!=3,r!=3 and r%3!=0,r!=3 and r%4!=0]
        stations.append(dict(network='NZ',code=f'S{r:02}',location='10',az=r*36.,dist=1e5,**dict(zip(['useZ','useN','useE'],use)),**dict(zip(['weightZ','weightN','weightE'],rng.uniform(.5,2,3)))))
    blocks=wf._jackknife_station_blocks(stations,npts); comps=sum(len(b['used_components']) for b in blocks)
    arrays=[rng.normal(size=(nr,ne,3,npts)) for _ in range(3)]
    # Independent reconstruction of design ordering and weights.
    designs=[np.vstack([a[r,:,j,:].T*st['weight'+c] for r,st in enumerate(stations) for j,c in enumerate('ZNE') if st['use'+c]]) for a in arrays]
    LT=[];LT3=[];W=np.zeros((comps*npts,comps*npts));offset=0
    for st in stations:
        used=[j for j,c in enumerate('ZNE') if st['use'+c]]; n=len(used)*npts
        mats=[np.linalg.cholesky(np.eye(npts)+.04*(x:=rng.normal(size=(npts,npts))).T@x).T for _ in range(3)]
        LT.append(mats)
        if n:
            x=rng.normal(size=(n,n));cross=np.linalg.cholesky(np.eye(n)+.03*x.T@x).T
        else:cross=np.empty((0,0))
        LT3.append(cross)
        if covmode=='cross': W[offset:offset+n,offset:offset+n]=cross
        elif covmode=='component':
            for k,j in enumerate(used):W[offset+k*npts:offset+(k+1)*npts,offset+k*npts:offset+(k+1)*npts]=mats[j]
        else: W[offset:offset+n,offset:offset+n]=np.eye(n)
        offset+=n
    factors=None if covmode=='none' else dict(LT=LT,LT3=LT3 if covmode=='cross' else [])
    D=rng.normal(size=(comps*npts,ns));D[:,1]+=designs[1]@rng.normal(size=ne)*5
    D[:,2]+=designs[2]@rng.normal(size=ne)*2
    Dw=W@D; Gs=[W@g for g in designs];q=np.sum(Dw**2,axis=0)
    shifts=[-2.,-1.,0.,1.]; d_shifts=[D[:,k,None] for k in range(ns)]
    cells=[]
    for j in range(len(arrays)):
        monkeypatch.setattr(inv,'_read_filter_trim_elemse',lambda *a, j=j:arrays[j])
        gp=inv.invert(str(j),d_shifts,q,[],[],nr,comps,stations,npts,npts,0.,0.,1.,deviatoric=deviatoric,covariance_factors=factors,store_station_normal_equations=True)
        k=gp['shift'];gp.update(id=str(j),x=0.,y=0.,z=8000.+1000*j,lat=-42.,lon=173.,err=False,shift_idx=k,shift=shifts[k]);cells.append(gp)
    native=max(cells,key=lambda gp:gp['VR'])
    inp=NS(stations=stations,event={'t':0.})
    sol=NS(inp=inp,grid=cells,g=NS(grid=cells,radius=0.,step_x=1000.),deviatoric=deviatoric,centroid=native,mt_decomp=mtc.decompose(mtc.a2mt(native['a'])))
    data=NS(npts_slice=npts,d_shifts=d_shifts,shifts=shifts)
    cova=NS(factorized_noise=bool(factors),has_covariance=bool(factors),LT=LT,LT3=LT3 if covmode=='cross' else [],Cd_inv_shifts=[])
    all_ids={wf._native_station_id(b['station']) for b in blocks}; omitted={'NZ.S01.10','NZ.S07.10'}
    def rows(ids):return np.concatenate([np.arange(b['slice'].start,b['slice'].stop) for b in blocks if wf._native_station_id(b['station']) in ids])
    def oracle(ids):
        ix=rows(ids); d=Dw[ix];q0=np.sum(d*d,axis=0);best=None
        for j,g in enumerate(Gs):
            a=np.linalg.lstsq(g[ix],d,rcond=None)[0];mis=np.sum((d-g[ix]@a)**2,axis=0);vr=1-mis/q0;k=int(np.argmax(vr))
            if best is None or vr[k]>best[0]:best=(vr[k],a[:,k],j,k,mis[k])
        return best
    def coeff(a):return np.r_[a,0.] if deviatoric else a
    for parent_ids in (all_ids,all_ids-omitted):
        pv,pa,pj,pk,pm=oracle(parent_ids)
        if parent_ids==all_ids:
            assert native['VR']==pytest.approx(pv,abs=1e-12);parent=None
        else:parent=dict(omitted=omitted,cell=dict(cells[pj],a=coeff(pa).reshape(6,1),shift_idx=pk,shift=shifts[pk],misfit=pm,VR=pv))
        t=wf.compute_station_jackknife(sol,data,cova,_parent=parent)
        assert set(t.station_id)==parent_ids
        assert t.full_station_data_energy_fraction.sum()==pytest.approx(1.)
        for r in t.itertuples():
            ids=parent_ids-{r.station_id};v,a,j,k,m=oracle(ids);ix=rows(ids)
            basevr=1-np.sum((Dw[ix,pk]-Gs[pj][ix]@pa)**2)/np.sum(Dw[ix,pk]**2)
            expected=mtc.a2mt(coeff(a).reshape(6,1),'USE')
            assert r.loo_variance_reduction==pytest.approx(v,abs=1e-11)
            assert r.loo_delta_VR_common==pytest.approx(v-basevr,abs=1e-11)
            assert [getattr(r,key) for key in wf.TENSOR_COLUMNS]==pytest.approx(expected,abs=1e-10)
            assert r.loo_centroid_time_shift_s==shifts[k]
            assert r.loo_depth_km==pytest.approx(8+j)
    assert native['VR']==pytest.approx(oracle(all_ids)[0],abs=1e-12)

@pytest.mark.parametrize('ylim',[(-10.,10.),(22.,3.)])
@pytest.mark.parametrize('background',[False,True])
def test_native_map_preserves_limits(wf, monkeypatch, ylim, background):
    """Exercise the actual native map renderer with a stub beachball import."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bb=types.ModuleType('obspy.imaging.beachball');bb.beach=lambda *a,**kw:None
    monkeypatch.setitem(sys.modules,'obspy.imaging.beachball',bb)
    monkeypatch.delitem(sys.modules,'BayesISOLA._plot_solution_maps',raising=False)
    maps=importlib.import_module('BayesISOLA._plot_solution_maps')
    from matplotlib.axes import Axes
    old=Axes.apply_aspect; fs=plt.rcParams['font.size'];seen=[]
    def save(*args,**kwargs):
        fig=plt.gcf();fig.canvas.draw();ax=fig.axes[0]
        seen.append((ax.get_xlim(),ax.get_ylim(),ax.get_adjustable()))
    monkeypatch.setattr(plt,'savefig',save)
    x=[-1.,1.,-1.,1.]; y=[4.,4.,7.,7.]
    # No beachball geometry is required to test the actual map layout.
    self=NS(grid=NS(step_x=1000.,shift_min=-2.,shift_max=2.),MT=NS(decompose=False,centroid={'VR':.8}))
    with wf._native_plot_context():
        maps.plot_map_backend(self,x,y,[0.,1.,-1.,.5] if background else None,[2.,4.,3.,5.] if background else None,
                              [np.zeros(6)]*4,['k']*4,[.01]*4,[False]*4,-2.,2.,*ylim,outfile='not-written.png')
    assert len(seen)==1
    assert seen[0][0]==pytest.approx((-2.,2.))
    assert seen[0][1]==pytest.approx(ylim)
    assert seen[0][2]=='box'
    assert Axes.apply_aspect is old
    assert plt.rcParams['font.size']==fs


def test_actual_input_log_ownership(wf, monkeypatch, tmp_path):
    """Use installed load_data log/close methods; stub unrelated acquisition imports."""
    import gc, ast
    from pathlib import Path
    path=Path(wf.__file__).with_name('load_data.py')
    tree=ast.parse(path.read_text()); cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='load_data')
    for stmt in cls.body:
        if isinstance(stmt,ast.ImportFrom):
            mod=types.ModuleType(stmt.module)
            for item in stmt.names:setattr(mod,item.name,lambda *a,**kw:None)
            monkeypatch.setitem(sys.modules,stmt.module,mod)
    monkeypatch.delitem(sys.modules,'BayesISOLA.load_data',raising=False)
    cls=importlib.import_module('BayesISOLA.load_data').load_data
    # The unpatched native class demonstrates the actual shared-handle bug.
    import copy
    original=cls(str(tmp_path/'original'))
    trial=copy.copy(original);del trial;gc.collect()
    assert original.logfile.closed
    with pytest.raises(ValueError,match='closed file'):original.log('native plot')
    production=cls(str(tmp_path/'production'))
    diagnostic=wf._copy_diagnostic_input(production)
    diagnostic.log('diagnostic only');del diagnostic;gc.collect()
    assert not production.logfile.closed
    production.log('native plot');production.close()
    assert (tmp_path/'production'/'log.txt').read_text()=='native plot\n'
