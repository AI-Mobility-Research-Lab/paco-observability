"""Meaningful nested-coverage regressions and arbitrary-set conservation tests."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulation'))
from parametric_ego_sweep import SensorConfig, compute_ego_occlusion
from information_attribution import attribute_information, task_information, cooperative_task_information


def object_at(tid, radius, angle, cls='pedestrian', length=.5, width=.5):
    a = math.radians(angle)
    return dict(track_id=tid, class_name=cls, bbox_center_x=radius*math.cos(a),
                bbox_center_y=radius*math.sin(a), bbox_dx=length, bbox_dy=width,
                bbox_dz=1.8, bbox_yaw=a)


def visible(frame, fov, radius=35, bins=1080, near=.1):
    return {k for k,v in compute_ego_occlusion(0,0,0,frame,
        SensorConfig(fov_deg=fov,range_m=radius,offset_x=0,near_blind_m=near,theta_bins=bins)).items() if v['visible']}


class InformationTests(unittest.TestCase):
    def test_arbitrary_non_nested_and_incomplete_infrastructure(self):
        result = attribute_information(range(6), {0,1}, {1,2}, {0,2,3})
        self.assertEqual(result['sets'], {'baseline':frozenset({0,1}),
            'onboard_recoverable':frozenset({2}), 'infrastructure_complementary':frozenset({3}),
            'unobserved':frozenset({4,5})})
        self.assertEqual(result['lost_set'], {0})
        self.assertEqual(result['rates']['net_onboard_increment'], 0)
        self.assertAlmostEqual(sum(result['rates'][k] for k in result['sets']), 1)
        self.assertFalse(result['nested'])

    def test_exhaustive_small_set_conservation(self):
        r=set(range(3));sets=[{j for j in r if mask&(1<<j)} for mask in range(8)]
        for b in sets:
            for u in sets:
                for i in sets:
                    a=attribute_information(r,b,u,i);parts=list(a['sets'].values())
                    self.assertEqual(set().union(*parts),r)
                    self.assertEqual(sum(map(len,parts)),len(r))
                    self.assertAlmostEqual(a['rates']['net_onboard_increment'],a['rates']['onboard_recoverable']-a['rates']['lost'])
                    self.assertAlmostEqual(a['rates']['cooperative'],a['rates']['upgrade']+a['rates']['replacement_infrastructure_gain'])
                    self.assertAlmostEqual(a['rates']['cooperative_retained'],1-a['rates']['unobserved'])

    def test_replacement_vs_retained_cooperation(self):
        result=attribute_information({1,2,3},{1},{2},{3})
        self.assertEqual(result['rates']['cooperative'],2/3)
        self.assertEqual(result['rates']['cooperative_retained'],1)
        self.assertEqual(result['rates']['cooperative_replacement'],2/3)
        recovered=attribute_information({1,2,3},{1},{2},{1,3})
        self.assertEqual(recovered['rates']['replacement_infrastructure_gain'],2/3)
        self.assertEqual(recovered['rates']['infrastructure_complementary'],1/3)

    def test_split_pair_cooperative_completion(self):
        result=cooperative_task_information({1},{2},{'pair':{1,2}},'all')
        self.assertEqual(result['onboard'],set())
        self.assertEqual(result['infrastructure'],set())
        self.assertEqual(result['cooperative'],{'pair'})
        self.assertEqual(result['complementary'],{'pair'})
        self.assertEqual(result['joint_only'],{'pair'})
        any_result=cooperative_task_information({1},{2},{'pair':{1,2}},'any')
        self.assertEqual(any_result['joint_only'],set())

    def test_weighted_reference(self):
        result=attribute_information({1,2,3},{1},{2},{3},weights={1:1,2:2,3:7})
        self.assertEqual(result['rates']['baseline'], .1)
        self.assertEqual(result['rates']['onboard_recoverable'], .2)
        self.assertEqual(result['rates']['infrastructure_complementary'], .7)
        self.assertAlmostEqual(result['rates']['net_onboard_increment'], .1)
        with self.assertRaises(ValueError):attribute_information({1},set(),set(),set(),{1:0})
        with self.assertRaises(ValueError):attribute_information({1},set(),set(),set(),{2:1})

    def test_task_lifting(self):
        units={'ab':{1,2},'bc':{2,3},'ac':{1,3}}
        for predicate in ('all','any'):
            b=task_information({1},units,predicate);u=task_information({1,2},units,predicate)
            self.assertLessEqual(b,u)
        self.assertEqual(task_information({1,2},units,'all'),{'ab'})
        self.assertEqual(task_information({1},units,'any'),{'ab','ac'})
        with self.assertRaises(ValueError):task_information({1},{'empty':set()})
        self.assertIsNone(attribute_information([],[],[],[])['rates']['baseline'])
        with self.assertRaises(ValueError):attribute_information([1],[2],[],[])


class CoverageTests(unittest.TestCase):
    def test_foV_boundaries_and_all_blockers(self):
        # A blocker outside the baseline FoV still casts a shadow into it.
        frame=pd.DataFrame([object_at(1,6,62,'car',4,3),object_at(2,20,59.8),
                            object_at(3,20,-59.999),object_at(4,20,60.001),
                            object_at(5,20,179.99),object_at(6,20,-179.99)])
        b,u=visible(frame,120),visible(frame,360)
        self.assertLessEqual(b,u)
        self.assertNotIn(2,b);self.assertNotIn(2,u)
        self.assertIn(3,b);self.assertNotIn(4,b)
        self.assertIn(5,u);self.assertIn(6,u)
        # A blocker inside the blind region still physically blocks a target.
        blind=pd.DataFrame([object_at(1,1,0,'car',.4,.4),object_at(2,10,0)])
        self.assertNotIn(2,visible(blind,120,near=1.5))

    def test_nesting_random_scenes_and_resolution(self):
        rng=np.random.default_rng(20261026)
        for bins in (360,1080,2160):
            for _ in range(40):
                frame=pd.DataFrame([object_at(j,float(rng.uniform(.2,70)),float(rng.uniform(-180,180)),
                    'car' if j%3==0 else 'pedestrian',float(rng.uniform(.3,6)),float(rng.uniform(.3,3))) for j in range(18)])
                previous=set()
                for fov in (1,20,60,90,120,150,180,270,359.9,360):
                    now=visible(frame,fov,bins=bins)
                    self.assertLessEqual(previous,now);previous=now
                previous=set()
                for radius in (1,5,15,35,70,100):
                    now=visible(frame,120,radius,bins)
                    self.assertLessEqual(previous,now);previous=now

    def test_parameter_limits(self):
        for fov in (0,-1,361,float('nan')):
            with self.assertRaises(ValueError):SensorConfig(fov_deg=fov)
        for kw in ({'theta_bins':0},{'theta_bins':1.2},{'range_m':1,'near_blind_m':2}):
            with self.assertRaises(ValueError):SensorConfig(**kw)
        self.assertEqual(visible(pd.DataFrame(),360),set())

if __name__=='__main__':unittest.main()
