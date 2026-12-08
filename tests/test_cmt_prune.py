"""Reference-independent replay and orchestration of archived native results.

Native trial calls are replaced by archived outputs; no waveform inversion is
performed by these tests. The release gate separately exercises native Axitra.
"""
import importlib.util
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_workflow_qc_integration import wf

FIXTURE = Path(__file__).parent / 'data' / 'pruning_replay_fixture.zip'

@pytest.fixture
def policy(wf, monkeypatch):
    path = Path(wf.__file__).with_name('cmt_prune.py')
    spec = importlib.util.spec_from_file_location('BayesISOLA.cmt_prune', path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_blind_archive_replay(policy):
    from validate_pruning_replay import validate
    validate(FIXTURE)


def test_all_blind_event_orchestration(policy, wf, monkeypatch, tmp_path):
    with zipfile.ZipFile(FIXTURE) as z:
        summary = pd.read_csv(z.open('v040_R6_VALID_summary.csv'))
        for _, row in summary.iterrows():
            prefix = f'{row.evid}/v040_R6_VALID/'
            directory = tmp_path / row.evid
            def restore(part, target):
                for name in z.namelist():
                    if not name.startswith(part):
                        continue
                    rel = name[len(part):]
                    if rel.startswith(('candidate_', 'pruning_')) or not rel:
                        continue
                    dest = target / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(name))
            restore(prefix, directory)
            event = pd.read_csv(directory/'metadata/event.csv').iloc[0]
            args = tuple(event[k] for k in ('event_id','origin_time','event_lon','event_lat','event_depth_km','magnitude'))
            options = dict(output_dir=directory, gf_store_dir=directory/'gf_store',
                           station_jackknife={'jackknife_min_stations':4,'consensus_values':{'min_valid_loo':5},'reserve_station_gf':True},
                           azimuth_control={'azimuth_selection':True,'minimum_stations':4,'azimuth_min_sectors':2})
            expected = pd.read_csv(z.open(prefix+'pruning_trials.csv'))
            calls = []
            baseline_file = directory/'results/solution_summary.csv'
            original = baseline_file.read_bytes()
            def fake(*a, **kw):
                assert a == args
                dest = Path(kw['output_dir'])
                trial = expected.iloc[len(calls)]
                assert dest.name == trial.trial_directory
                assert kw['waveform_source'] == 'local'
                assert kw['gf_store_dir'] == options['gf_store_dir']
                assert Path(kw['station_df']) == directory/'metadata/stations_downloaded.csv'
                for mode in ('before','after'):
                    value = trial['drop_'+mode]
                    assert ','.join(kw['drop_stations'][mode] or ()) == ('' if pd.isna(value) else value)
                calls.append(dest.name)
                restore(prefix+dest.name+'/', dest)
                return dict(inputs=SimpleNamespace(outdir=str(dest)), gf={'source':'axitra','path':str(dest/'green')}, result_paths={})
            monkeypatch.setattr(wf,'run_auto_cmt',fake)
            decision,trials,work = policy.auto_prune(args,options)
            assert decision['selected_directory'] == row.selected_directory
            assert decision['outcome'] == row.outcome
            assert np.isclose(decision['selected_VR'],row.selected_VR)
            assert len(calls) == len(trials) == len(work) == int(row.n_trials)
            assert baseline_file.read_bytes() == original
            assert (directory/'pruning_decision.csv').is_file()
            assert (directory/'pruning_trials.csv').is_file()
    with pytest.raises(ValueError, match='fractional VR'):
        policy.auto_prune(args,options,vr_target=70)
