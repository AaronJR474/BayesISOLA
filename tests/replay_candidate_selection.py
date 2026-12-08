"""Replay informed candidate screening against the user's archived CSV outputs.

Usage: python tests/replay_candidate_selection.py /path/to/result/archives
No native inversion, GeoNet reference tensor or GF calculation is used.
"""
from pathlib import Path
import argparse
import zipfile
import numpy as np
import pandas as pd
from BayesISOLA._jackknife_consensus import (
    informed_sets, normalize_consensus, tensor_ned, tensor_distance, TENSOR_COLUMNS,
)

CASES = {
    '2026p530771': None,
    '2016p858340': '2016p858340_results.zip',
    '2016p862339': '2016p862339_depth95_xs.zip',
    '2016p862339_after': '2016p862339_after.zip',
    '2016p862339_before': '2016p862339_before.zip',
    '2021p218272': '2021p218272_baseline.zip',
    '2021p218272_pruned': '2021p218272_pruned.zip',
}


def load_case(root, archive):
    if archive is None:
        return [pd.read_csv(root / f) for f in (
            'station_jackknife(1).csv', 'jackknife_summary.csv', 'solution_summary.csv')]
    with zipfile.ZipFile(root / archive) as z:
        return [pd.read_csv(z.open('results/' + f)) for f in (
            'station_jackknife.csv', 'jackknife_summary.csv', 'solution_summary.csv')]


def replay(root):
    rows = []
    for label, archive in CASES.items():
        t, s, baseline = load_case(root, archive)
        mt = tensor_ned(baseline.iloc[0][[key[4:] for key in TENSOR_COLUMNS]])
        t['loo_to_baseline_tensor_distance'] = [
            tensor_distance(mt, tensor_ned(row)) for row in t[list(TENSOR_COLUMNS)].to_numpy(float)
        ]
        cfg = normalize_consensus({k: s.iloc[0][k] for k in normalize_consensus()})
        hypotheses = informed_sets(t, s, cfg, allow_pairs=label != '2016p862339_after')
        singles = [a[0] for a, _ in hypotheses if len(a) == 1]
        pairs = [a for a, _ in hypotheses if len(a) == 2]
        rows.append(dict(case=label, stability=s.iloc[0].stability_status,
                         individual_candidates=';'.join(singles),
                         pair_candidates=';'.join('+'.join(p) for p in pairs),
                         n_individual=len(singles), n_pairs=len(pairs)))
        assert len(singles) <= 4 and len(pairs) <= 6
        if label == '2026p530771':
            assert not pairs
        elif label == '2016p858340':
            assert {'NZ.LTZ.10','NZ.MQZ.10'} <= set(singles) and not pairs
        elif label == '2016p862339':
            assert ('NZ.MRZ.10','NZ.NNZ.10') in pairs
        elif label == '2016p862339_after':
            assert 'NZ.WVZ.10' in singles and not pairs
        elif label == '2016p862339_before':
            assert 'NZ.TSZ.10' in singles
        elif label == '2021p218272':
            assert singles == ['NZ.RTZ.10'] and not pairs
    return pd.DataFrame(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = replay(args.root)
    print(result.to_string(index=False))
    if args.output:
        result.to_csv(args.output,index=False)
