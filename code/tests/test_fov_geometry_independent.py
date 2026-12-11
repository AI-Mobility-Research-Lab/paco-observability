#!/usr/bin/env python3
"""Independent directional visibility oracle: local-coordinate ray/slab geometry.

No production corner-angle, angular-span, bin-set, or visibility helpers are used
by the oracle. It preserves the paper's center-order and nearest-corner-range
threshold; it tests the angular geometry, not a new physical range model.
Random cases exclude sensor-inside-box and tangent/bin-boundary ambiguities.
"""
from pathlib import Path
import argparse, importlib.util, json, math, sys, hashlib
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
DEFAULT=P.parent/'simulation'
LEGACY=P/'parametric_ego_sweep_baseline_4952a6c.py'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

def obj(tid,x,y,dx=4.,dy=2.,yaw=0.,cls='car'):
    return dict(track_id=tid,bbox_center_x=x,bbox_center_y=y,bbox_dx=dx,bbox_dy=dy,bbox_dz=1.8,bbox_yaw=yaw,class_name=cls)

def point(tid,r,a,cls='pedestrian'):
    return obj(tid,r*math.cos(math.radians(a)),r*math.sin(math.radians(a)),.5,.5,0,cls)

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))

def ray_hits_box(o,theta,sx=0.,sy=0.):
    """Slab intersection of a positive ray and an oriented rectangle."""
    c,s=math.cos(o['bbox_yaw']),math.sin(o['bbox_yaw'])
    ox,oy=sx-o['bbox_center_x'],sy-o['bbox_center_y']
    origin=(c*ox+s*oy,-s*ox+c*oy)
    direction=(math.cos(theta-o['bbox_yaw']),math.sin(theta-o['bbox_yaw']))
    near,far=0.,float('inf')
    for origin_i,direction_i,halfsize in zip(origin,direction,(o['bbox_dx']/2,o['bbox_dy']/2)):
        if abs(direction_i)<1e-14:
            if abs(origin_i)>halfsize:return False
            continue
        a,b=(-halfsize-origin_i)/direction_i,(halfsize-origin_i)/direction_i
        near=max(near,min(a,b));far=min(far,max(a,b))
        if far<near:return False
    return far>=near

def own_corners(o):
    c,s=math.cos(o['bbox_yaw']),math.sin(o['bbox_yaw'])
    return [(o['bbox_center_x']+c*x-s*y,o['bbox_center_y']+s*x+c*y)
            for x in (-o['bbox_dx']/2,o['bbox_dx']/2) for y in (-o['bbox_dy']/2,o['bbox_dy']/2)]

def oracle(objects,target,sensor,heading=0.,sx=0.,sy=0.):
    x,y=target['bbox_center_x']-sx,target['bbox_center_y']-sy
    theta=math.atan2(y,x);radius=math.hypot(x,y);bearing=wrap(theta-heading)
    if abs(bearing)>math.radians(sensor.fov_deg)/2:return 'out_of_fov'
    if not sensor.near_blind_m<radius<=sensor.range_m:return 'out_of_range'
    earlier=[]
    for other in objects:
        if other['track_id']==target['track_id']:continue
        if other['class_name'] not in {'car','truck'}:continue
        if math.hypot(other['bbox_center_x']-sx,other['bbox_center_y']-sy)>=radius:continue
        if ray_hits_box(other,theta,sx,sy):
            earlier.append(min(math.hypot(cx-sx,cy-sy) for cx,cy in own_corners(other)))
    return 'occluded' if earlier and radius>min(earlier)+.5 else 'visible'

def rotate_translate(objects,angle,tx,ty):
    out=[];c,s=math.cos(angle),math.sin(angle)
    for o in objects:
        q=o.copy();x,y=o['bbox_center_x'],o['bbox_center_y']
        q.update(bbox_center_x=tx+c*x-s*y,bbox_center_y=ty+s*x+c*y,bbox_yaw=o['bbox_yaw']+angle);out.append(q)
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-dir',type=Path,default=DEFAULT);ap.add_argument('--random-per-fov',type=int,default=300);ap.add_argument('--output-dir',type=Path,default=Path.cwd()/'fov_regression_results');ap.add_argument('--legacy-source',type=Path,default=LEGACY if LEGACY.exists() else None);args=ap.parse_args()
    output=args.output_dir;output.mkdir(parents=True,exist_ok=True)
    d=args.source_dir;sys.path.insert(0,str(d))
    canonical=load('parametric_ego_sweep',d/'parametric_ego_sweep.py')
    vertical=load('review_vertical',d/'compute_3d_occlusion_comparison.py')
    behavior=load('review_behavior',d/'compute_behavioral_observability.py')
    legacy=load('legacy_sweep_for_regression',args.legacy_source) if args.legacy_source else None
    checks=[];failures=[];negative_controls=[]
    # Endpoint conventions: zero-angular-width inputs and tangency with a FoV edge.
    # These are discretization-contract tests, not claims of sub-bin ray accuracy.
    boundary_checks=[]
    for name,degrees,fov,expected_bins in [
        ('zero_angular_width_front',[0,0,0,0],120,[180]),
        ('point_on_upper_fov_edge',[60,60,60,60],120,[359]),
        ('point_on_lower_fov_edge',[-60,-60,-60,-60],120,[0]),
        ('point_outside_fov',[61,61,61,61],120,[]),
        ('arc_tangent_to_upper_edge',[60,70,75,80],120,[359]),
        ('arc_tangent_to_lower_edge',[-80,-75,-70,-60],120,[0]),
        ('zero_width_rear_wrap',[180,180,180,180],360,[0,359]),
    ]:
        actual=canonical._occluder_angular_bins(np.radians(degrees),math.radians(fov)/2,360)
        record={'case':name,'expected_bins':expected_bins,'actual_bins':actual}
        boundary_checks.append(record)
        if actual!=expected_bins:failures.append(record)
    def run(name,objects,fov,targetid=2,expected=None,heading=0.,ex=0.,ey=0.,offset=0.,random=False):
        sensor=canonical.SensorConfig(fov_deg=fov,range_m=100.,near_blind_m=.5,offset_x=offset,offset_y=0.,theta_bins=360)
        target=next(o for o in objects if o['track_id']==targetid)
        sx=ex+offset*math.cos(heading);sy=ey+offset*math.sin(heading)
        ref=oracle(objects,target,sensor,heading,sx,sy)
        if expected is not None:assert ref==expected,(name,ref,expected)
        df=pd.DataFrame(objects)
        got=canonical.compute_ego_occlusion(ex,ey,heading,df,sensor)[targetid]['reason']
        vert=vertical.classify_frame(df,ex,ey,heading,sensor)
        # Only target carries the pedestrian label in each constructed scene.
        vg=next(r[1] for r in vert if r[0]=='pedestrian');vg={'occ2d':'occluded','vis2d':'visible','out':ref if ref in {'out_of_fov','out_of_range'} else 'out'}[vg]
        ego=obj(999,ex,ey,dx=12,dy=8,yaw=heading)
        frame=pd.DataFrame([ego]+objects)
        bg=behavior.partner_status(frame,999,targetid,sensor)['reason']
        br=behavior.reference_status(frame,999,targetid,sensor)[1]
        old=legacy.compute_ego_occlusion(ex,ey,heading,df,sensor)[targetid]['reason'] if legacy else None
        result={'case':name,'fov_deg':fov,'oracle':ref,'canonical':got,'vertical':vg,'behavior':bg,'behavior_scalar':br,'legacy':old,'random':random}
        checks.append(result)
        if any(v!=ref for v in (got,vg,bg,br)):failures.append(result|{'objects':objects,'heading':heading,'ex':ex,'ey':ey,'offset':offset})
        if old is not None and old!=ref:negative_controls.append(result)
    cases=[
        ('partial_upper_fov',[obj(1,2,5,2,2),point(2,15,57)],120,'occluded'),
        ('partial_lower_fov',[obj(1,2,-5,2,2),point(2,15,-57)],120,'occluded'),
        ('fov_spanned_no_corners_inside',[obj(1,5,0,2,4),point(2,15,0)],20,'occluded'),
        ('rear_wrap_positive',[obj(1,-5,0,2,2),point(2,15,177)],360,'occluded'),
        ('rear_wrap_negative',[obj(1,-5,0,2,2),point(2,15,-177)],360,'occluded'),
        ('rear_wrap_front_clear',[obj(1,-5,0,2,2),point(2,15,0)],360,'visible'),
        ('rear_wide_fov_positive',[obj(1,-5,0,2,4),point(2,15,170)],350,'occluded'),
        ('rear_wide_fov_negative',[obj(1,-5,0,2,4),point(2,15,-170)],350,'occluded'),
        ('rear_wide_fov_front_clear',[obj(1,-5,0,2,4),point(2,15,0)],350,'visible'),
        ('behind_ego_outside_forward_fov',[obj(1,-5,0,2,2),point(2,15,0)],120,'visible'),
        ('target_in_front_of_blocker',[obj(1,8,0,4,2),point(2,3,0)],120,'visible'),
        ('box_does_not_occlude_itself',[obj(1,5,0,4,2),point(2,15,45)],120,'visible'),
        ('nonvehicle_does_not_block',[obj(1,5,0,4,2,cls='bicycle'),point(2,15,0)],120,'visible'),
        ('target_outside_fov',[obj(1,5,0,4,2),point(2,15,90)],120,'out_of_fov'),
        ('target_out_of_range',[obj(1,5,0,4,2),point(2,120,45)],120,'out_of_range'),
        ('nearest_corner_range_approximation_retained',[obj(1,5,0,2,20),point(2,8,0)],120,'visible'),
        ('multiple_prior_blockers',[obj(1,5,3,2,2),obj(3,8,0,2,2),point(2,20,0)],120,'occluded'),
        ('rear_wrap_outer_corner_positive',[obj(1,-6.176501655804909,1.9392826125739973,4.680532365122901,3.102071284514319,-0.9217456057489453),obj(2,-19.32996235285803,9.352877694683873,.5,.5,0,'pedestrian')],360,'occluded'),
        ('rear_wrap_outer_corner_negative',[obj(1,-5.828588517571373,-.33556943144902385,2.858482127287249,2.404104591997151,2.519957305593511),obj(2,-20.401575989383037,-4.243578684840243,.5,.5,0,'pedestrian')],360,'occluded'),
        ('rear_wrap_rotated_box_negative',[obj(1,-4.592989453747226,-1.4206365764566098,3.0151210250957505,2.8649228815589733,-1.5147764771323287),obj(2,-15.539071130295603,-12.283376811334898,.5,.5,0,'pedestrian')],360,'occluded'),
    ]
    for name,objects,fov,expected in cases:
        run(name,objects,fov,expected=expected)
        # Rigid transform plus nonzero offset keeps sensor at the same relative geometry.
        heading=2.713;tx,ty=91.3,-24.7
        transformed=rotate_translate(objects,heading,tx,ty);offset=1.5
        run(name+'_rigid_transform',transformed,fov,expected=expected,heading=heading,ex=tx-offset*math.cos(heading),ey=ty-offset*math.sin(heading),offset=offset)
    # A single blocker must pass classification before insertion into its own shadow.
    s=canonical.SensorConfig(offset_x=0.,offset_y=0.,near_blind_m=.5)
    lone=canonical.compute_ego_occlusion(0.,0.,0.,pd.DataFrame([obj(1,5,0,4,2)]),s)[1]
    assert lone['visible'] and lone['occluded_by'] is None,'object self-occlusion'
    rng=np.random.default_rng(20261022);skipped=0
    for fov in (20,60,120,180,270,330,350,360):
        accepted=0
        while accepted<args.random_per_fov:
            dist=float(rng.uniform(4,16));angle=float(rng.uniform(-math.pi,math.pi));dx=float(rng.uniform(1.5,5));dy=float(rng.uniform(1,3.5));yaw=float(rng.uniform(-math.pi,math.pi))
            blocker=obj(1,dist*math.cos(angle),dist*math.sin(angle),dx,dy,yaw)
            # Balanced random/near-blocker target directions exercise intersections frequently.
            ta=float(angle+rng.uniform(-.5,.5)) if accepted%2 else float(rng.uniform(-math.pi,math.pi));ta=wrap(ta)
            binwidth=2*math.pi/360
            cornerangles=[math.atan2(y,x) for x,y in own_corners(blocker)]
            half=math.radians(fov)/2
            if min(abs(wrap(ta-a)) for a in cornerangles)<2.2*binwidth or abs(abs(ta)-half)<2.2*binwidth:
                skipped+=1;continue
            target=point(2,dist+15,math.degrees(ta));objects=[blocker,target]
            run('random_%d_%d'%(fov,accepted),objects,fov,random=True);accepted+=1
    summary={'source_dir':str(d),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [d/'parametric_ego_sweep.py',d/'compute_3d_occlusion_comparison.py',d/'compute_behavioral_observability.py']},'oracle':'independent positive-ray oriented-rectangle slab intersection; nearest-corner-range and center sorting retained','number_of_scenes':len(checks),'engine_comparisons':4*len(checks),'boundary_contract_checks':boundary_checks,'analytic_scenes':sum(not c['random'] for c in checks),'random_scenes':sum(c['random'] for c in checks),'skipped_boundary_ambiguous_candidates':skipped,'corrected_failures':failures,'legacy_negative_control_run':legacy is not None,'legacy_mismatch_count':len(negative_controls),'legacy_analytic_failures':[c for c in negative_controls if not c['random']],'oracle_status_counts':{k:sum(c['oracle']==k for c in checks) for k in ('visible','occluded','out_of_fov','out_of_range')},'self_occlusion_check':'passed','self_exclusion_check':'behavioral caller with injected ego tested in every scene','limitations':['sensor-containing boxes excluded: existing approximation not changed','boundary quantization excluded in random oracle comparison','not a validation of nearest-corner-range approximation or omitted static obstacles','no empirical detector-performance claim']}
    (output/'fov_geometry_independent_results.json').write_text(json.dumps(summary,indent=2))
    (output/'fov_geometry_all_checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['corrected_failures','source_sha256','legacy_analytic_failures']},indent=2))
    if failures:print('FAILURES',json.dumps(failures[:10],indent=2));sys.exit(1)
if __name__=='__main__':main()
