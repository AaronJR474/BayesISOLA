"""Fixed-grid conditional network tests; no FDSN or Axitra required."""
import gc
import io
import sys
import numpy as np
import pandas as pd
import pytest
from test_collective_jackknife_v040 import wf, _setup_native
from test_frequency_settings_v040 import ARGS, _options


def test_conditional_against_direct_least_squares(wf, monkeypatch, tmp_path):
    _, calls, designs, obs = _setup_native(wf,monkeypatch,tmp_path)
    # Two stations strongly favour a competing tensor, rather than merely
    # carrying orthogonal residuals as in the existing synthetic fixture.
    for sid in ('NZ.S01.10','NZ.S10.10'):
        g = designs[sid][0]
        d = g @ np.array([8.,4.,2.,-3.,1.])
        obs[sid] = np.stack([.7*d,d,.5*d],axis=1)
    run=wf.run_auto_cmt(*ARGS,**_options(tmp_path))
    r=run['results']; summary=r['jackknife_summary'].iloc[0]
    assert summary.conditional_status=='evaluated', r['jackknife_combinations'].to_string()
    parent=set(summary.conditional_parent_omitted_stations.split(','))
    assert len(parent)==2
    active=set(r['station_jackknife'].station_id)
    retained=active-parent
    ct=r['conditional_station_jackknife']
    assert set(ct.station_id)==retained
    assert len(r['conditional_jackknife_pairwise'])==len(retained)*(len(retained)-1)//2
    assert r['conditional_jackknife_summary'].iloc[0].n_active_stations==len(retained)
    assert ct.full_station_data_energy_fraction.sum()==pytest.approx(1.)
    assert r['station_jackknife'].full_station_data_energy_fraction.sum()==pytest.approx(1.)
    factors={wf._native_station_id(st):1.+.01*i for i,st in enumerate(run['inputs'].stations)}
    def oracle(ids):
        ids=sorted(ids);D=np.vstack([obs[s]*factors[s] for s in ids]);q=np.sum(D*D,axis=0)
        best=(-np.inf,None,None)
        for j in range(2):
            G=np.vstack([designs[s][j]*factors[s] for s in ids]);a=np.linalg.lstsq(G,D,rcond=None)[0]
            vr=1-np.sum((D-G@a)**2,axis=0)/q;k=int(np.argmax(vr))
            if vr[k]>best[0]:best=(vr[k],a[:,k],k)
        return best
    parent_vr,pa,pk=oracle(retained)
    q_parent=sum(np.sum((obs[s][:,pk]*factors[s])**2) for s in retained)
    for row in ct.itertuples():
        ids=retained-{row.station_id};vr,a,k=oracle(ids)
        assert row.loo_variance_reduction==pytest.approx(vr,abs=1e-10)
        mt=wf._moment_tensor_matrix_from_a(np.r_[a,0.])
        assert np.array([getattr(row,key) for key in wf.TENSOR_COLUMNS])==pytest.approx(wf.tensor_use(mt),abs=1e-9)
        assert row.full_station_data_energy_fraction==pytest.approx(np.sum((obs[row.station_id][:,pk]*factors[row.station_id])**2)/q_parent)
        # Re-evaluate parent on the exact common station set at its own optimum.
        # Locate parent grid via direct least squares to avoid a hidden reference.
        D=np.vstack([obs[s]*factors[s] for s in sorted(retained)])
        j=max(range(2),key=lambda j: 1-np.sum((D[:,pk]-np.vstack([designs[s][j]*factors[s] for s in sorted(retained)])@pa)**2)/np.sum(D[:,pk]**2))
        d=np.concatenate([obs[s][:,pk]*factors[s] for s in sorted(ids)])
        G=np.vstack([designs[s][j]*factors[s] for s in sorted(ids)])
        cv=1-np.sum((d-G@pa)**2)/np.sum(d*d)
        assert row.loo_baseline_VR_common==pytest.approx(cv,abs=1e-10)
        assert row.loo_delta_VR_common==pytest.approx(vr-cv,abs=1e-10)
    for row in r['jackknife_combinations'].loc[lambda t:t.solution_computed].itertuples():
        ids=(active-set(row.omitted_stations.split(',')))|set(filter(None,row.replacement_stations.split(',')))
        assert row.VR==pytest.approx(oracle(ids)[0],abs=1e-10)
        assert len(row.omitted_stations.split(','))<=3
    for key in ('conditional_station_jackknife','conditional_jackknife_pairwise','conditional_jackknife_summary'):
        assert (tmp_path/'results'/f'{key}.csv').is_file()
    assert len(calls)==1
    assert set(run['station_selection'].loc[lambda t:t.active_in_inversion,'station_id'])==active
    assert pd.read_csv(tmp_path/'metadata'/'stations_loaded.csv').active_in_inversion.all()
    # The new diagnostic stage must leave the preferred solution intact.
    assert run['solution'].centroid['VR']==pytest.approx(oracle(active)[0],abs=1e-10)
    assert not any('_station_GtG' in gp for gp in run['solution'].grid)


def test_diagnostic_input_log_is_independent(wf):
    class Inputs:
        def __init__(self):self.logfile=io.StringIO()
        def __del__(self):self.logfile.close()
    original=Inputs(); trial=wf._copy_diagnostic_input(original)
    assert trial.logfile is not original.logfile
    trial.logfile.write('trial');del trial;gc.collect()
    assert not original.logfile.closed
    original.logfile.write('still open')


def test_native_plot_context_restores_rcparams(wf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    original = Axes.apply_aspect
    fontsize = plt.rcParams['font.size']
    with pytest.raises(RuntimeError):
        with wf._native_plot_context():
            plt.rcParams['font.size'] = 90
            assert Axes.apply_aspect is original
            raise RuntimeError('synthetic render failure')
    assert plt.rcParams['font.size'] == fontsize
    assert Axes.apply_aspect is original


def test_conditional_invalid_loo_does_not_abort_baseline(wf, monkeypatch, tmp_path):
    _, calls, designs, obs = _setup_native(wf, monkeypatch, tmp_path)
    for sid in ('NZ.S01.10', 'NZ.S10.10'):
        g = designs[sid][0]
        d = g @ np.array([8.,4.,2.,-3.,1.])
        obs[sid] = np.stack([.7*d,d,.5*d],axis=1)
    original = wf.compute_station_jackknife
    def invalidate(*args, **kwargs):
        rows = original(*args, **kwargs)
        if kwargs.get('_parent') is not None:
            # Match the fields present when every conditional tensor is invalid.
            rows = rows[['station_id','full_station_data_energy_fraction']].copy()
            rows['heldout_rms_whitened_residual'] = np.nan
            rows['qc_flags'] = 'invalid_loo_tensor'
        return rows
    monkeypatch.setattr(wf,'compute_station_jackknife',invalidate)
    run = wf.run_auto_cmt(*ARGS,**_options(tmp_path))
    results = run['results']
    assert results['jackknife_summary'].iloc[0].conditional_status=='evaluated'
    assert results['conditional_jackknife_summary'].iloc[0].stability_status=='insufficient_evidence'
    assert results['jackknife_combinations'].omitted_stations.str.split(',').str.len().max()<=2
    assert len(calls)==1
