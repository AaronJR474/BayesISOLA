"""Run the release gate against an installed wheel, outside the checkout.

Requires the complete source checkout and a clean environment with the wheel,
pytest and its dependencies installed. No network access is needed.
"""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def local_smoke(output):
    """Exercise real local waveform processing, Axitra, exports and pruning."""
    import numpy as np
    import pandas as pd
    from BayesISOLA.workflows import run_auto_cmt
    from BayesISOLA.cmt_prune import auto_prune
    example = ROOT / 'examples/2026p530771'
    event = pd.read_csv(example/'metadata/event.csv').iloc[0]
    stations = pd.read_csv(example/'metadata/stations_downloaded.csv',dtype={'location':str})
    for col, folder in [('waveform_path','waveforms'),('stationxml_path','stationxml')]:
        stations[col] = stations[col].map(lambda p: str(example/'raw'/folder/str(p).replace('\\','/').rsplit('/',1)[-1]))
    stations = stations.loc[stations.waveform_path.map(lambda p: Path(p).is_file()) & stations.stationxml_path.map(lambda p: Path(p).is_file())].copy()
    if len(stations) < 6:
        raise RuntimeError('Local example does not contain sufficient complete waveform/response pairs.')
    args = tuple(event[k] for k in ('event_id','origin_time','event_lon','event_lat','event_depth_km','magnitude'))
    depth = float(event.event_depth_km)
    options = dict(output_dir=output,crust_file=example/'input/crustal.dat',
                   waveform_source='local',station_df=stations,max_radius_km=float(event.max_radius_km),
                   grid_radius_km=1.,grid_min_depth_km=depth-1,grid_max_depth_km=depth+1,
                   step_x_km=1.,step_z_km=1.,add_rupture_length=False,max_grid_points=30,
                   adaptive_grid_search=False,time_unc_s=2.,freqmin=.02,freqmax=.05,
                   gf_store_dir=output/'gf_store',waveform_qc=False,detect_mouse=False,
                   azimuth_control={'azimuth_selection':True,'minimum_stations':4,'azimuth_min_sectors':2,'azimuth_max_stations_per_sector':2},
                   station_jackknife={'jackknife_min_stations':4,'consensus_values':{'min_valid_loo':5},'reserve_station_gf':True},
                   n_uncertainty=None,plot=False,show=False,html_output=False,write_report=False)
    run_auto_cmt(*args,**options)
    source = output/'results/solution_summary.csv'
    baseline = source.read_bytes()
    solution = pd.read_csv(source).iloc[0]
    assert np.isfinite(solution.variance_reduction)
    support = pd.read_csv(output/'results/jackknife_summary.csv').iloc[0]
    assert int(support.n_active_stations)>=6 and int(support.n_valid_loo)>=5
    record,trials,_ = auto_prune(args,options)
    assert record['status']=='pruning_complete' and len(trials)<=2
    assert source.read_bytes()==baseline
    assert (output/record['selected_directory']/'results/solution_summary.csv').is_file()
    assert (output/'pruning_trials.csv').is_file() and (output/'pruning_decision.csv').is_file()
    print('PASS: native local baseline, jackknife, optional pruning and exports.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New directory for test XML and local inversion products.')
    args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    # Change directory before importing the installed package.
    os.chdir(output)
    import BayesISOLA
    import obspy
    from BayesISOLA._paths import axitra_executable
    package=Path(BayesISOLA.__file__).resolve()
    if package.is_relative_to(ROOT):
        raise RuntimeError('Source checkout shadows installed wheel. Run in a clean wheel environment without PYTHONPATH.')
    assert version('BayesISOLA')=='0.4.0'
    for name in ('gr_xyz','elemse'):
        assert axitra_executable(name).is_file()
        assert (ROOT/'fortran/axitra'/f'{name}.for').is_file(), 'Incomplete source checkout'
    env=dict(os.environ,MPLBACKEND='Agg');env.pop('PYTHONPATH',None)
    report=output/'pytest.xml'
    subprocess.run([sys.executable,'-m','pytest','-q',str(ROOT/'tests'),f'--junitxml={report}'],cwd=output,env=env,check=True)
    tree=ET.parse(report)
    if tree.findall('.//skipped'):
        raise RuntimeError('Release suite contains skipped tests; inspect pytest.xml before release.')
    local_smoke(output/'local_cmt')
    print('PASS: installed-wheel release gate.')

if __name__=='__main__':
    main()
