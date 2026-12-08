"""Collective station-omission diagnostics, independent of the GF backend.

The consensus population is the conventional active-network leave-one-out
(LOO) solutions only. Candidate omissions/substitutions are diagnostic and never
change the preferred inversion. Angles describe DC orientation; normalized
full-tensor distances additionally retain non-DC information.
"""
from __future__ import annotations

from itertools import combinations
from typing import Mapping
import math
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

CONSENSUS_DEFAULTS = dict(min_frac=2/3, max_kagan_deg=20.,
                          strong_disagreement_deg=40., min_valid_loo=6,
                          min_valid_frac=2/3)
TENSOR_COLUMNS = tuple('loo_'+x for x in ('Mrr','Mtt','Mpp','Mrt','Mrp','Mtp'))
PAIR_COLUMNS = ('station_omitted_i','station_omitted_j','kagan_deg','tensor_distance',
                'delta_Mw','horizontal_distance_km','depth_difference_km',
                'centroid_distance_km','time_difference_s')
COMBINATION_COLUMNS = ('candidate_id','analysis_type','analysis_reason','omitted_stations',
    'replacement_stations','n_stations','n_azimuth_sectors','azimuthal_gap_deg',
    'gf_available','solution_computed','status','VR','delta_VR_common','Mw',
    'Mrr','Mtt','Mpp','Mrt','Mrp','Mtp','centroid_lat','centroid_lon','centroid_depth_km',
    'centroid_time_shift_s','centroid_time','kagan_to_baseline_deg','kagan_to_consensus_deg',
    'tensor_distance_to_consensus','group_kagan_deg','condition_number','on_grid_edge',
    'tensor_distance_to_baseline','parent_omitted_stations')


def normalize_consensus(values=None):
    """Merge partial overrides with defaults and reject invalid thresholds."""
    if values is None:
        values = {}
    if not isinstance(values, Mapping):
        raise TypeError('consensus_values must be a mapping.')
    unknown = set(values) - set(CONSENSUS_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown consensus_values keys: {sorted(unknown)}')
    out = {**CONSENSUS_DEFAULTS, **values}
    for key in ('min_frac','min_valid_frac'):
        out[key] = float(out[key])
        if not 0 < out[key] <= 1:
            raise ValueError(f'{key} must be in (0, 1].')
    for key in ('max_kagan_deg','strong_disagreement_deg'):
        out[key] = float(out[key])
        if not 0 < out[key] <= 120:
            raise ValueError(f'{key} must be in (0, 120].')
    if out['strong_disagreement_deg'] < out['max_kagan_deg']:
        raise ValueError('strong_disagreement_deg must be >= max_kagan_deg.')
    n = out['min_valid_loo']
    if isinstance(n, bool) or not np.isfinite(float(n)) or int(n) != float(n) or int(n) < 2:
        raise ValueError('min_valid_loo must be an integer >= 2.')
    out['min_valid_loo'] = int(n)
    return out


def tensor_use(mt):
    """Six USE components of a symmetric NED tensor, in physical units."""
    return np.array([mt[2,2],mt[0,0],mt[1,1],mt[0,2],-mt[1,2],-mt[0,1]], float)


def tensor_ned(values):
    """Convert six USE components (rr,tt,pp,rt,rp,tp) to NED."""
    rr,tt,pp,rt,rp,tp = np.asarray(values, float)
    return np.array([[tt,-tp,rt],[-tp,pp,-rp],[rt,-rp,rr]])


def tensor_distance(a,b):
    """Frobenius distance between unit-norm full tensors (0 to 2)."""
    na,nb = np.linalg.norm(a),np.linalg.norm(b)
    return float(np.linalg.norm(a/na-b/nb)) if na>0 and nb>0 else np.nan


def angle(a, b, kagan):
    """DC orientation distance; exact eigenvalue degeneracy is undefined."""
    try:
        for mt in (a, b):
            vals = np.linalg.eigvalsh(mt)
            span = float(vals[-1] - vals[0])
            if not np.isfinite(vals).all() or span <= 0 or np.min(np.diff(vals)) <= 1e-8 * span:
                return np.nan
        v = float(kagan(a,b))
        return v if np.isfinite(v) and 0 <= v <= 120.000001 else np.nan
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return np.nan


def _mad(x):
    x = np.asarray(x,float); x=x[np.isfinite(x)]
    return float(np.median(np.abs(x-np.median(x)))) if len(x) else np.nan


def _num(row,key):
    try: return float(row.get(key,np.nan))
    except (ValueError,TypeError): return np.nan


def collective(table, baseline_mt, config, kagan):
    """Return enriched LOO table, unique pair table, summary, group medoids.

    Only finite, nonzero tensors with defined DC orientation are clustered.
    Undefined pairwise distances are retained as missing and prevent a consensus
    claim; failed omissions remain in the denominator of the valid fraction.
    Compact groups are complete-linkage clusters with deterministic input order.
    """
    t=table.copy().reset_index(drop=True)
    for col in TENSOR_COLUMNS:
        if col not in t: t[col]=np.nan
    if 'station_id' not in t: t['station_id']=pd.Series(dtype=str)
    for col in ('loo_consensus_group','loo_to_consensus_kagan_deg','loo_to_consensus_tensor_distance','heldout_residual_robust_z'):
        t[col]=np.nan
    t['loo_consensus_member']=False
    t['loo_strong_disagreement']=False
    t['loo_valid_mechanism']=False
    t['loo_group_medoid']=False
    residual=pd.to_numeric(t.get('heldout_rms_whitened_residual',pd.Series(np.nan,index=t.index)),errors='coerce')
    r=residual.to_numpy(float); finite=np.isfinite(r)
    if finite.any():
        med=np.median(r[finite]); mad=_mad(r)
        if mad>0: t['heldout_residual_robust_z']=(r-med)/(1.4826*mad)
        else: t['heldout_residual_robust_z']=np.where(finite,np.where(r>med, np.inf,np.where(r<med,-np.inf,0)),np.nan)
    t['loo_to_baseline_tensor_distance'] = np.nan
    for i in t.index:
        mt = tensor_ned(t.loc[i,list(TENSOR_COLUMNS)])
        if np.isfinite(mt).all():
            t.at[i,'loo_to_baseline_tensor_distance'] = tensor_distance(baseline_mt,mt)
    valid=[]; mts={}
    for i in sorted(t.index,key=lambda i:str(t.at[i,'station_id'])):
        mt=tensor_ned(t.loc[i,list(TENSOR_COLUMNS)])
        if np.isfinite(mt).all() and np.linalg.norm(mt)>0 and np.isfinite(angle(mt,mt,kagan)):
            valid.append(i); mts[i]=mt
    n=len(valid); K=np.zeros((n,n)); pairs=[]
    for a,b in combinations(range(n),2):
        i,j=valid[a],valid[b]; u,v=t.loc[i],t.loc[j]
        k=angle(mts[i],mts[j],kagan); K[a,b]=K[b,a]=k
        dx=_num(u,'loo_x_km')-_num(v,'loo_x_km'); dy=_num(u,'loo_y_km')-_num(v,'loo_y_km')
        dz=abs(_num(u,'loo_depth_km')-_num(v,'loo_depth_km')); h=math.hypot(dx,dy)
        pairs.append(dict(station_omitted_i=u.station_id,station_omitted_j=v.station_id,kagan_deg=k,
            tensor_distance=tensor_distance(mts[i],mts[j]),delta_Mw=abs(_num(u,'loo_Mw')-_num(v,'loo_Mw')),
            horizontal_distance_km=h,depth_difference_km=dz,centroid_distance_km=math.hypot(h,dz),
            time_difference_s=abs(_num(u,'delta_time_s')-_num(v,'delta_time_s'))))
    p=pd.DataFrame(pairs,columns=PAIR_COLUMNS)
    groups=[]; medoids={}; group_members={}
    if n and np.isfinite(K).all():
        labels=fcluster(linkage(squareform(K,checks=False),method='complete'),config['max_kagan_deg'],criterion='distance') if n>1 else [1]
        groups=[np.flatnonzero(np.asarray(labels)==label) for label in sorted(set(labels))]
        groups.sort(key=lambda g:(-len(g), tuple(str(t.at[valid[i],'station_id']) for i in g)))
        for group,g in enumerate(groups,1):
            idx=int(g[np.argmin(K[np.ix_(g,g)].sum(axis=1))]); medoids[group]=mts[valid[idx]]
            group_members[group]=[valid[x] for x in g]
            t.at[valid[idx], 'loo_group_medoid'] = True
            for i in group_members[group]: t.at[i,'loo_consensus_group']=group
        t.loc[valid,'loo_valid_mechanism']=True
    enough=n>=config['min_valid_loo'] and len(t)>0 and n/len(t)>=config['min_valid_frac'] and bool(groups)
    largest=len(groups[0]) if groups else 0
    fraction=largest/n if n else np.nan
    exists=bool(enough and fraction>=config['min_frac'])
    # If a tie meets a deliberately relaxed min_frac, do not claim a unique consensus.
    if len(groups)>1 and len(groups[0])==len(groups[1]): exists=False
    medoid=None; bangle=np.nan; status='insufficient_evidence' if not enough else 'ambiguous'
    if exists:
        g=groups[0]; mi=valid[int(g[np.argmin(K[np.ix_(g,g)].sum(axis=1))])]; medoid=mts[mi]
        bangle=angle(baseline_mt,medoid,kagan)
        status='baseline_orientation_undefined' if not np.isfinite(bangle) else ('stable' if bangle<=config['max_kagan_deg'] else 'consensus_baseline_disagreement')
        for i in valid:
            k=angle(mts[i],medoid,kagan); t.at[i,'loo_to_consensus_kagan_deg']=k
            t.at[i,'loo_to_consensus_tensor_distance']=tensor_distance(mts[i],medoid)
            t.at[i,'loo_strong_disagreement']=bool(k>config['strong_disagreement_deg'])
        t.loc[group_members[1],'loo_consensus_member']=True
    else: mi=None
    def median(col):
        x=pd.to_numeric(p[col],errors='coerce').dropna(); return float(x.median()) if len(x) else np.nan
    def mad(col): return _mad(pd.to_numeric(t.loc[valid,col],errors='coerce')) if col in t else np.nan
    summary=dict(n_active_stations=len(t),n_valid_loo=n,loo_valid_fraction=n/len(t) if len(t) else np.nan,
        consensus_exists=exists,consensus_n=largest if exists else 0,
        consensus_fraction=fraction if exists else np.nan,
        consensus_fraction_attempted=largest/len(t) if exists else np.nan,
        largest_group_n=largest,largest_group_fraction=fraction,n_mechanism_groups=len(groups),
        group_sizes=','.join(str(len(g)) for g in groups),consensus_medoid_station=t.at[mi,'station_id'] if exists else None,
        consensus_max_kagan_deg=float(K[np.ix_(groups[0],groups[0])].max()) if exists else np.nan,
        baseline_to_consensus_kagan_deg=bangle,median_pairwise_kagan_deg=median('kagan_deg'),
        median_pairwise_tensor_distance=median('tensor_distance'),loo_Mw_MAD=mad('loo_Mw'),
        loo_depth_MAD_km=mad('loo_depth_km'),loo_time_MAD_s=mad('delta_time_s'),
        loo_DC_MAD=mad('loo_DC_percent'),loo_CLVD_MAD=mad('loo_CLVD_percent'),loo_ISO_MAD=mad('loo_ISO_percent'),
        loo_centroid_spread_km=median('centroid_distance_km'),
        loo_grid_edge_fraction=float(t.loc[valid,'loo_on_grid_edge'].astype(float).mean()) if n and 'loo_on_grid_edge' in t else np.nan,
        stability_status=status,**config)
    energy = pd.to_numeric(t.get('full_station_data_energy_fraction', pd.Series(np.nan,index=t.index)),errors='coerce').to_numpy(float)
    if len(energy) and np.isfinite(energy).all() and np.all(energy >= 0) and np.isclose(energy.sum(),1.):
        summary.update(effective_station_count=float(1/np.sum(energy**2)),
                       max_station_energy_fraction=float(energy.max()),
                       top2_station_energy_fraction=float(np.sort(energy)[-2:].sum()))
    else:
        summary.update(effective_station_count=np.nan,max_station_energy_fraction=np.nan,top2_station_energy_fraction=np.nan)
    return t,p,pd.DataFrame([summary]),medoid,medoids,group_members


FIT_IMPROVEMENT_MIN = 0.0025  # VR fraction: 0.25 percentage points.

def informed_sets(table, summary, config, *, allow_pairs=True):
    """Return at most four individual and six pair hypotheses, deterministically.

    Retain residual outliers and representatives of competing groups. Admit
    omissions improving retained-network VR by at least 0.25 percentage points
    (VR is stored as a fraction). A pair scan is warranted by ambiguity, strong
    orientation disagreement, baseline disagreement or multiple residual outliers.
    Consensus membership is not a requirement. No triples are guessed here:
    the conditional jackknife investigates a third omission on a reduced network.
    These are diagnostic screens, not significance tests or acceptance rules.
    """
    if table.empty or summary.empty:
        return []
    s = summary.iloc[0]
    status = s['stability_status']
    if status == 'insufficient_evidence':
        return []
    t = table.loc[table['loo_valid_mechanism']].copy()
    if t.empty:
        return []
    t['_outlier'] = t['heldout_residual_robust_z'] > 3.5
    t['_approach'] = t['loo_consensus_member'] & (status == 'consensus_baseline_disagreement')
    t['_influential'] = t['loo_strong_disagreement']
    t['_fit_value'] = pd.to_numeric(t.get('loo_delta_VR_common', pd.Series(np.nan,index=t.index)), errors='coerce')
    t['_fit'] = t['_fit_value'] >= FIT_IMPROVEMENT_MIN
    t['_tensor'] = pd.to_numeric(t.get('loo_to_baseline_tensor_distance', pd.Series(np.nan,index=t.index)), errors='coerce')
    t['_competing'] = False
    if not bool(s['consensus_exists']):
        sizes = t.groupby('loo_consensus_group').size()
        coherent = sizes[sizes >= max(2, math.ceil(len(t)*.25))]
        if len(coherent) >= 2:
            reps = (t.loc[t.loo_consensus_group.isin(coherent.index)]
                    .sort_values(['_outlier','heldout_rms_whitened_residual','station_id'],ascending=[False,False,True])
                    .groupby('loo_consensus_group',sort=False).head(1))
            t.loc[reps.index,'_competing'] = True
    grouped = (status in ('ambiguous','consensus_baseline_disagreement','baseline_orientation_undefined')
               or t['_influential'].any() or t['_outlier'].sum() >= 2)
    t = t.loc[t['_outlier'] | t['_approach'] | t['_influential'] | t['_competing'] | t['_fit']]
    # Preserve outliers and competing group representatives, then rank by actual
    # common-network improvement, using full-tensor change as a tie breaker.
    t = t.sort_values(['_outlier','_competing','_approach','_fit_value','_tensor',
                       'heldout_rms_whitened_residual','station_id'],
                      ascending=[False,False,False,False,False,False,True]).head(4)
    singles = []
    for _,r in t.iterrows():
        reason = ('residual_outlier' if r['_outlier'] else
                  'competing_mechanism_group' if r['_competing'] else
                  'baseline_consensus_disagreement' if r['_approach'] else
                  'fit_improvement' if r['_fit'] else 'strong_omission_disagreement')
        singles.append(((str(r.station_id),), reason))
    out = list(singles)
    if allow_pairs and grouped:
        out.extend((tuple(sorted(c)), 'joint_informed_omissions')
                   for c in combinations(t.station_id.astype(str),2))
    return out
