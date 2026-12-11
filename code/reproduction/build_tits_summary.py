#!/usr/bin/env python3
"""Assemble newly computed scene, task, temporal, and sensitivity evidence.

Requires outputs of the T-ITS reruns. Does not import legacy numerical results.
Private temporal rows are used for independent count/partition validation only.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import pandas as pd
import numpy as np
from reproduce_tits_attribution import summarize

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis-dir',type=Path,required=True)
    a=p.parse_args();out=a.analysis_dir
    d=json.loads((out/'information_attribution.json').read_text())
    t=json.loads((out/'temporal/behavioral_observability_summary.json').read_text())
    c=t['historical_baseline'];b=c['fov_120']['visible_count'];u=c['fov_360']['visible_count'];n=c['fov_120']['n_perspective_frames']
    assert n==c['fov_360']['n_perspective_frames'] and t['validation']['candidate_perspective_frame_nesting_violations']==0
    def task(key,label,b,u,n,nconf,weighting,**extra):
        return dict(task_id=key,label=label,baseline=b/n,upgrade=u/n,cooperative=1.,onboard_recoverable=(u-b)/n,
            infrastructure_complementary=(n-u)/n,unobserved=0.,lost=0.,weighting=weighting,n_configurations=nconf,
            n_units=n,baseline_count=int(b),upgrade_count=int(u),**extra)
    diag=t['diagnostics'];primary_cohort=t['cohorts']['eligible_2s']['all:all']
    n_persp=primary_cohort['n_ordered_perspectives'];n_pairs=primary_cohort['n_unordered_pairs']
    additions=[task('ego_partner','Ego conflict partner',b,u,n,n,'equal weight per eligible ordered ego-partner-frame',
        n_ordered_perspectives=diag['selected_ordered_perspectives'],
        n_unordered_pairs=diag['selected_unordered_vehicle_involved_pairs'])]
    frame=pd.read_csv(out/'private_temporal/ordered_perspective_frames.csv');primary=frame[frame.horizon_s==2]
    b=int(primary.fov_120_visible.sum());u=int(primary.fov_360_visible.sum());n=len(primary)
    assert not (primary.fov_120_visible&~primary.fov_360_visible).any()
    assert n==20*n_persp and primary.groupby(['ego_tid','partner_tid']).ngroups==n_persp
    additions.append(task('temporal_partner','Temporal ego-partner availability',b,u,n,n_persp,
        'equal weight per complete 2-second ordered perspective, with 20 samples each',
        n_ordered_perspectives=n_persp,n_unordered_pairs=n_pairs,horizon_s=2.,baseline_unavailable_s=2*(1-b/n),
        upgrade_unavailable_s=2*(1-u/n)))
    d['tasks']=[x for x in d['tasks'] if x['task_id'] not in {'ego_partner','temporal_partner'}]+additions
    d['checks'].update(candidate_nesting_violations=t['validation']['candidate_perspective_frame_nesting_violations'],
        temporal_nesting_violations=t['validation']['temporal_sample_nesting_violations'])
    d['temporal_provenance']=t['provenance'];d['temporal_design']=t['design']
    (out/'information_attribution.json').write_text(json.dumps(d,indent=2)+'\n')
    grid=pd.read_parquet(out/'paired_per_configuration.parquet')
    grid['approach']=grid.approach_index.map(dict(enumerate(['north','south','east','west'])))
    masks=pd.read_parquet(out/'private_grid/grid_geometry_masks_private.parquet')
    joined=grid.merge(masks,on=['frame_idx','approach','ego_x','ego_y'],validate='one_to_one',how='left')
    assert len(joined)==2447580 and not joined.sensor_inside_vehicle_box.isna().any()
    subs=[('all',np.ones(len(joined),dtype=bool)),('sensor_outside_all_vehicle_footprints',~joined.sensor_inside_vehicle_box)]
    subs += [('center_clearance_'+str(v)+'m',joined.nearest_vehicle_center_distance_m>=v) for v in (1.5,2,2.5,3,4)]
    geometry=[]
    for name,mask in subs:
        z=joined.loc[mask];geometry.append(dict(subset=name,n_configurations=len(z),removed_fraction=1-len(z)/len(joined),
            sensor_inside_vehicle_count=int(z.sensor_inside_vehicle_box.sum()),tasks=summarize(z)))
    (out/'grid_attribution_sensitivity.json').write_text(json.dumps(dict(results=geometry,
        source_sha256=sha(out/'paired_per_configuration.parquet'),masks_sha256=sha(out/'private_grid/grid_geometry_masks_private.parquet')),indent=2)+'\n')
    res=[]
    for bins,path in [(360,out/'resolution_360'),(1080,out),(2160,out/'resolution_2160')]:
        sd=pd.read_csv(path/'sensitivity_summary.csv')
        for r in sd[(sd.range_m==35)&sd.fov_deg.isin([120,360])].to_dict('records'):
            res.append(dict(theta_bins_full_circle=bins,angular_width_deg=360/bins,**r))
    (out/'angular_resolution_sensitivity.json').write_text(json.dumps(dict(frame_count=800,poses_per_frame=60,
        same_frame_sample=True,weighting='mean per nonempty frame-pose ratio',results=res),indent=2)+'\n')
    for row in d['tasks']:
        assert abs(row['baseline']+row['onboard_recoverable']+row['infrastructure_complementary']+row['unobserved']-1)<1e-12
        assert row['lost']==0
    files=['information_attribution.json','sensitivity_summary.csv','sensitivity_provenance.json','angular_resolution_sensitivity.json',
        'grid_attribution_sensitivity.json','grid_sensor_inside_boxes.json','vertical_rerun.json','confidence_rerun.json',
        'ego_near_miss_observability.json','direct_geometry_replay.json','temporal/behavioral_observability_summary.json',
        'temporal/aggregate_summary.csv','temporal/aggregate_timecourse.csv']
    optional=['vehicle_as_ego.json','lead.json','spatial_class_variation.json']
    files += [x for x in optional if (out/x).exists()]
    (out/'TITS_RESULT_MANIFEST.json').write_text(json.dumps(dict(geometry_sha256=d['provenance']['geometry_sha256'],
        inputs={k:v for k,v in d['provenance'].items() if k.endswith('_sha256')},
        artifact_scope='aggregate outputs newly computed with one full-circle angular lattice; private trajectories excluded',
        files=[dict(path=x,sha256=sha(out/x),bytes=(out/x).stat().st_size) for x in files]),indent=2)+'\n')
    print(json.dumps(additions,indent=2));print('Built manifest, task summary, and matched-support robustness summaries.')
if __name__=='__main__':main()
