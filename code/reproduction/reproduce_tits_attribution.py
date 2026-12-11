#!/usr/bin/env python3
"""Recompute paired PACO task attribution from pinned, access-controlled inputs.

One full-circle occlusion pass per pose supports every FoV/range comparison:
physical blockers do not depend on target eligibility. All main scope estimates
are means of nonempty per-configuration ratios; candidate pair tasks are pooled
pair-frame-pose units. No trajectory identifiers are included in public outputs.
"""
from pathlib import Path
import argparse, hashlib, json, math, multiprocessing as mp, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'simulation'))
import parametric_ego_sweep as geometry

FOVS=(60,90,120,150,180,360)
RANGES=(35,50,75,100,150,200)
COLUMNS=['frame_idx','approach_index','ego_x','ego_y','scene_total','scene_b','scene_u',
         'nearby_total','nearby_b','nearby_u','conflict_zone_total','conflict_zone_b','conflict_zone_u',
         'pairs_total','both_b','both_u','any_b','any_u','baseline_out_fov','baseline_out_range',
         'baseline_occluded','upgrade_out_range','upgrade_occluded','lost']
SENS_COLUMNS=['frame_idx','approach_index','ego_x','ego_y','fov_deg','range_m','scene','nearby','conflict_zone']
CTX={}

def initialize(bins, egos):
    CTX.update(sensor=geometry.SensorConfig(fov_deg=360,range_m=200,theta_bins=bins),egos=egos)

def work(task):
    fi,frame,pairs,sensitivity=task
    in_zone={int(r.track_id):math.hypot(r.bbox_center_x-7.5,r.bbox_center_y-8)<=20 for r in frame.itertuples(index=False)}
    records=[];curves=[]
    for ai,ex,ey,heading in CTX['egos']:
        vis=geometry.compute_ego_occlusion(ex,ey,heading,frame,CTX['sensor'])
        tids=np.fromiter(vis,dtype=np.int64)
        distance=np.array([v['range_m'] for v in vis.values()])
        bearing=np.array([v['bearing_rel_deg'] for v in vis.values()])
        available=np.array([v['visible'] for v in vis.values()],dtype=bool)
        near=distance<=15;zone=np.array([in_zone[t] for t in tids]);inside=distance<=35
        # Exact FoV comparison in radians, matching the engine at its boundary.
        fov_mask=np.abs(np.radians(bearing)) <= math.radians(120)/2
        upgrade=available&inside;baseline=upgrade&fov_mask
        bset=set(tids[baseline]);uset=set(tids[upgrade])
        both_b=both_u=any_b=any_u=0
        for a,b in pairs:
            both_b+=a in bset and b in bset;both_u+=a in uset and b in uset
            any_b+=a in bset or b in bset;any_u+=a in uset or b in uset
        eligible_range=(distance>CTX['sensor'].near_blind_m)&inside
        row=[fi,ai,ex,ey,len(vis),sum(baseline),sum(upgrade),sum(near),sum(baseline&near),sum(upgrade&near),
             sum(zone),sum(baseline&zone),sum(upgrade&zone),len(pairs),both_b,both_u,any_b,any_u,
             sum(~fov_mask),sum(fov_mask&~eligible_range),sum(fov_mask&eligible_range&~available),
             sum(~eligible_range),sum(eligible_range&~available),len(bset-uset)]
        assert row[5]+row[18]+row[19]+row[20]==row[4]
        assert row[6]+row[21]+row[22]==row[4]
        records.append(row)
        if sensitivity:
            for fov in FOVS:
                fm=np.abs(np.radians(bearing))<=math.radians(fov)/2
                for radius in (RANGES if fov in (120,360) else (35,)):
                    status=available&fm&(distance<=radius)
                    curves.append([fi,ai,ex,ey,fov,radius,np.mean(status),np.mean(status[near]) if near.any() else np.nan,
                                   np.mean(status[zone]) if zone.any() else np.nan])
    return np.array(records,dtype=float),np.array(curves,dtype=float)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def summarize(d):
    tasks=[]
    for key,label in [('scene','Intersection-wide scene'),('nearby','Nearby road users'),('conflict_zone','Conflict zone')]:
        t=d[key+'_total'];valid=t>0;b=d[key+'_b'];u=d[key+'_u']
        rates_b=b[valid]/t[valid];rates_u=u[valid]/t[valid]
        tasks.append(dict(task_id=key,label=label,baseline=float(rates_b.mean()),upgrade=float(rates_u.mean()),
            cooperative=1.,onboard_recoverable=float((rates_u-rates_b).mean()),infrastructure_complementary=float((1-rates_u).mean()),
            unobserved=0.,lost=0.,weighting='equal weight per nonempty frame-pose configuration',
            n_configurations=int(valid.sum()),n_units=int(t.sum()),baseline_count=int(b.sum()),upgrade_count=int(u.sum()),
            pooled_baseline=float(b.sum()/t.sum()),pooled_upgrade=float(u.sum()/t.sum())))
    for key,label in [('both','Third-party conflict: both participants'),('any','Third-party conflict: at least one participant')]:
        n=int(d.pairs_total.sum())
        if not n:continue
        b=int(d[key+'_b'].sum());u=int(d[key+'_u'].sum())
        tasks.append(dict(task_id='third_party_'+key,label=label,baseline=b/n,upgrade=u/n,cooperative=1.,
            onboard_recoverable=(u-b)/n,infrastructure_complementary=(n-u)/n,unobserved=0.,lost=0.,
            weighting='equal weight per eligible candidate pair-frame-pose',n_configurations=int((d.pairs_total>0).sum()),
            n_units=n,baseline_count=b,upgrade_count=u))
    return tasks

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tracks',type=Path,required=True);p.add_argument('--near-misses',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--n-procs',type=int,default=12);p.add_argument('--theta-bins',type=int,default=1080)
    p.add_argument('--max-frames',type=int,default=0);p.add_argument('--sample-only',action='store_true');args=p.parse_args()
    if args.n_procs < 1 or args.max_frames < 0:
        p.error('n-procs must be positive and max-frames nonnegative')
    geometry.SensorConfig(theta_bins=args.theta_bins)
    args.out_dir=args.out_dir.expanduser().resolve()
    package=Path(__file__).resolve().parents[2]
    if args.out_dir == package or package in args.out_dir.parents:
        p.error('outputs must be outside the source checkout')
    start=time.monotonic();args.out_dir.mkdir(parents=True,exist_ok=True)
    tracks=pd.read_parquet(args.tracks);nm=pd.read_parquet(args.near_misses)
    if tracks.duplicated(['frame_idx','track_id']).any():
        raise ValueError('duplicate object/frame reference units')
    numeric=['bbox_center_x','bbox_center_y','bbox_dx','bbox_dy','bbox_yaw']
    if not np.isfinite(tracks[numeric].to_numpy()).all() or (tracks[['bbox_dx','bbox_dy']] <= 0).any().any():
        raise ValueError('invalid reference geometry')
    pair_keys=pd.DataFrame(dict(frame=nm.frame_idx,a=np.minimum(nm.track_id_a,nm.track_id_b),b=np.maximum(nm.track_id_a,nm.track_id_b)))
    if pair_keys.duplicated().any():
        raise ValueError('duplicate candidate pair/frame task units')
    all_frames=np.sort(tracks.frame_idx.unique());sample=set(all_frames[np.linspace(0,len(all_frames)-1,800).astype(int)].tolist())
    selected=sorted(sample) if args.sample_only else all_frames.tolist()
    if args.max_frames:selected=selected[:args.max_frames]
    groups={int(f):g for f,g in tracks[tracks.frame_idx.isin(selected)].groupby('frame_idx')}
    pairs={int(f):list(zip(g.track_id_a.astype(int),g.track_id_b.astype(int))) for f,g in nm.groupby('frame_idx')}
    egos=[(ai,x,y,h) for ai,lane in enumerate(geometry.DEFAULT_APPROACHES) for x,y,h in lane.sample_positions()]
    tasks=[]
    for f,g in groups.items():
        ids=set(g.track_id);pp=[(a,b) for a,b in pairs.get(f,[]) if a in ids and b in ids]
        tasks.append((f,g,pp,f in sample))
    print('START',len(tasks),'frames',len(egos),'poses','bins',args.theta_bins,flush=True)
    results=[];curves=[]
    with mp.Pool(args.n_procs,initializer=initialize,initargs=(args.theta_bins,egos)) as pool:
        for i,(row,curve) in enumerate(pool.imap_unordered(work,tasks,chunksize=16)):
            results.append(row)
            if len(curve):curves.append(curve)
            if (i+1)%500==0:print('PROGRESS',i+1,len(tasks),'elapsed',round(time.monotonic()-start,1),flush=True)
    d=pd.DataFrame(np.concatenate(results),columns=COLUMNS).sort_values(['frame_idx','approach_index','ego_x','ego_y']).reset_index(drop=True)
    d.to_parquet(args.out_dir/'paired_per_configuration.parquet',index=False)
    provenance=dict(tracks_sha256=digest(args.tracks),candidates_sha256=digest(args.near_misses),
        geometry_sha256=digest(Path(geometry.__file__)),runner_sha256=digest(__file__),
        theta_bins_full_circle=args.theta_bins,angular_width_deg=360/args.theta_bins,frame_count=len(selected),
        configuration_count=len(d),ego_positions_per_frame=len(egos),range_m=35,baseline_fov_deg=120,upgrade_fov_deg=360,
        reference='accepted roadside detections',infrastructure='same accepted reference; ideal information transfer',
        sample_only=args.sample_only,max_frames=args.max_frames,elapsed_seconds=time.monotonic()-start,
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__))
    checks=dict(nested_lost_units=int(d.lost.sum()),object_count_conservation=bool(((d.scene_b+d.baseline_out_fov+d.baseline_out_range+d.baseline_occluded)==d.scene_total).all()),
        upgrade_count_conservation=bool(((d.scene_u+d.upgrade_out_range+d.upgrade_occluded)==d.scene_total).all()),
        scope_monotonicity=all(bool((d[k+'_b']<=d[k+'_u']).all()) for k in ['scene','nearby','conflict_zone','both','any']))
    assert checks['nested_lost_units']==0 and all(v for k,v in checks.items() if k!='nested_lost_units')
    result=dict(tasks=summarize(d),provenance=provenance,checks=checks,
        counts_per_configuration={c:float(d[c].mean()) for c in COLUMNS[4:]},
        by_approach={name:summarize(d[d.approach_index==ai]) for ai,name in enumerate(['north','south','east','west'])})
    (args.out_dir/'information_attribution.json').write_text(json.dumps(result,indent=2)+'\n')
    if curves:
        s=pd.DataFrame(np.concatenate(curves),columns=SENS_COLUMNS).sort_values(['frame_idx','approach_index','ego_x','ego_y','fov_deg','range_m']).reset_index(drop=True)
        s.to_parquet(args.out_dir/'sensitivity_per_configuration.parquet',index=False)
        ss=s.groupby(['fov_deg','range_m'])[['scene','nearby','conflict_zone']].mean().reset_index()
        ss.to_csv(args.out_dir/'sensitivity_summary.csv',index=False)
        (args.out_dir/'sensitivity_provenance.json').write_text(json.dumps(dict(provenance=provenance,frame_ids=sorted(s.frame_idx.unique().astype(int).tolist()),sample='800 evenly indexed frames across sorted full record, floor of linspace'),indent=2)+'\n')
    print(json.dumps(result['tasks'],indent=2));print('DONE elapsed',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
