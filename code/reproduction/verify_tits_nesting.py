#!/usr/bin/env python3
"""Independent-entrypoint replay of direct and reused geometry on real scenes.

Optional legacy comparison quantifies nonnested classifications before the
constant full-circle-lattice correction. No private object IDs are exported.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, math, sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'simulation'))
import parametric_ego_sweep as current

def load_legacy(path):
    spec=importlib.util.spec_from_file_location('legacy_visibility',path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tracks',type=Path,required=True)
    p.add_argument('--legacy-source',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    tr=pd.read_parquet(args.tracks);frames=np.sort(tr.frame_idx.unique());sample=frames[np.linspace(0,len(frames)-1,80).astype(int)]
    frames={int(f):g for f,g in tr[tr.frame_idx.isin(sample)].groupby('frame_idx')}
    egos=[(n,x,y,h) for n,x,y,h in current.build_ego_grid(current.DEFAULT_APPROACHES)][::5]
    old=load_legacy(args.legacy_source) if args.legacy_source else None
    counters=dict(configurations=0,objects=0,new_lost=0,legacy_lost=0,reused_direct_mismatches=0,baseline_changed=0,upgrade_changed=0)
    first_counterexample=None
    for fi,g in frames.items():
        for name,x,y,h in egos:
            b=current.compute_ego_occlusion(x,y,h,g,current.SensorConfig(fov_deg=120))
            u=current.compute_ego_occlusion(x,y,h,g,current.SensorConfig(fov_deg=360))
            broad=current.compute_ego_occlusion(x,y,h,g,current.SensorConfig(fov_deg=360,range_m=200))
            counters['configurations']+=1;counters['objects']+=len(b)
            for tid in b:
                counters['new_lost']+=b[tid]['visible'] and not u[tid]['visible']
                reused=broad[tid]['visible'] and broad[tid]['range_m']<=35 and abs(math.radians(broad[tid]['bearing_rel_deg']))<=math.radians(120)/2
                counters['reused_direct_mismatches']+=reused!=b[tid]['visible']
            if old:
                ob=old.compute_ego_occlusion(x,y,h,g,old.SensorConfig(fov_deg=120))
                ou=old.compute_ego_occlusion(x,y,h,g,old.SensorConfig(fov_deg=360))
                for tid in b:
                    lost=ob[tid]['visible'] and not ou[tid]['visible']
                    counters['legacy_lost']+=lost
                    counters['baseline_changed']+=ob[tid]['visible']!=b[tid]['visible']
                    counters['upgrade_changed']+=ou[tid]['visible']!=u[tid]['visible']
                    if lost and first_counterexample is None:
                        first_counterexample=dict(approach=name,legacy_baseline_status=ob[tid]['reason'],legacy_upgrade_status=ou[tid]['reason'],
                            corrected_baseline_status=b[tid]['reason'],corrected_upgrade_status=u[tid]['reason'],
                            target_range_m=b[tid]['range_m'],target_relative_bearing_deg=b[tid]['bearing_rel_deg'])
    result=dict(counts={k:int(v) for k,v in counters.items()},first_legacy_nesting_counterexample=first_counterexample,
        sample_frames=sample.tolist(),ego_grid_stride=5,tracks_sha256=hashlib.sha256(args.tracks.read_bytes()).hexdigest(),
        current_geometry_sha256=hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
        legacy_geometry_sha256=hashlib.sha256(args.legacy_source.read_bytes()).hexdigest() if old else None)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['counts'],indent=2))
    assert not counters['new_lost'] and not counters['reused_direct_mismatches']
    if old:assert counters['legacy_lost']>0,'sample did not expose intended regression'
if __name__=='__main__':main()
