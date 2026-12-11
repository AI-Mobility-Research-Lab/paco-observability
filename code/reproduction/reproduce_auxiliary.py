#!/usr/bin/env python3
"""Portable path adapter of the 22 October corrected auxiliary rerun; scientific loops retained."""
from pathlib import Path
import sys, json, hashlib, argparse
import numpy as np,pandas as pd
from _reproduction_paths import parser, prepare
p = parser('Recompute direct vertical or confidence aggregates using the fixed 800-frame design.')
p.add_argument('mode', choices=['vertical', 'confidence'])
a = prepare(p.parse_args())
root, out, f = a.source_dir, a.out_dir, a.tracks
sys.path.insert(0, str(root))
from parametric_ego_sweep import SensorConfig, DEFAULT_APPROACHES, compute_ego_occlusion
from compute_3d_occlusion_comparison import analyze, HS_GRID
df=pd.read_parquet(f);frames=np.sort(df.frame_idx.unique());sample=frames[np.linspace(0,len(frames)-1,800).astype(int)];by={fr:g for fr,g in df[df.frame_idx.isin(sample)].groupby('frame_idx')};egos=[p for lane in DEFAULT_APPROACHES for p in lane.sample_positions()]
res={'input_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'n_sample_frames':len(sample),'frame_ids':sample.tolist(),'n_egos':len(egos),'n_object_frame_ego_observations':sum(map(len,by.values()))*len(egos),'frame_sampling':'800 evenly indexed over sorted frames with detections; numpy linspace endpoints and floor(int)','source_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['parametric_ego_sweep.py','compute_3d_occlusion_comparison.py','compute_confidence_robustness.py']}}
print('START',a.mode,res['n_object_frame_ego_observations'],flush=True)
if a.mode=='vertical':
 res['sensor_height_m']=1.8;res['height_grid_m']=HS_GRID;res['results']={}
 for fov in [120,360]:
  rows,baseline,curve=analyze(fov,by,sample,egos,1.8);res['results'][str(fov)]={'rows':rows,'baseline':baseline,'height_curve':curve};print('DONE FOV',fov,flush=True)
else:
 values={120:[],360:[]};scores=[]
 for i,fr in enumerate(sample):
  g=by[fr];scr=dict(zip(g.track_id,g.score));rr={f:SensorConfig(fov_deg=f) for f in [120,360]}
  for ex,ey,eh in egos:
   runs={f:compute_ego_occlusion(ex,ey,eh,g,rr[f]) for f in [120,360]}
   for tid in g.track_id:
    scores.append(float(scr[tid]))
    for f in [120,360]:values[f].append(runs[f].get(tid,{}).get('visible',False))
  if i%100==0:print(i,flush=True)
 scores=np.array(scores);values={f:np.array(v,dtype=bool) for f,v in values.items()};taus=np.round(np.arange(.30,.96,.05),2)
 res['thresholds']=taus.tolist();res['series']={'v2i':[float(np.mean(scores>=t)) for t in taus]};res['series'].update({('forward120' if f==120 else 'surround360'):[float(np.mean(v&(scores>=t))) for t in taus] for f,v in values.items()});res['heatmap']=[[float(np.mean((values[360]&(scores>=ta))|(scores>=tr))) for tr in taus] for ta in taus]
 res['nested_visibility_violations']=int(np.sum(values[120]&~values[360]))
(out/(a.mode+'_rerun.json')).write_text(json.dumps(res,indent=2)+'\n');print('SAVED',a.mode,flush=True)
