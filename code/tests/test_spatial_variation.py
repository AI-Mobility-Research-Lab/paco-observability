"""Accounting regression: targets and shadow-casting blockers are different units."""
from pathlib import Path
import sys
import unittest
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reproduction'))
import reproduce_spatial_variation as spatial


def obj(tid, cls, x):
    return dict(track_id=tid, class_name=cls, bbox_center_x=x, bbox_center_y=0.,
                bbox_dx=1., bbox_dy=1., bbox_yaw=0.)


class ShadowAccounting(unittest.TestCase):
    def test_multiple_targets_one_blocker_occurrence_and_fov_scope(self):
        source=Path(__file__).resolve().parents[1]/'simulation'
        spatial.initialize(source, [('north', 0, 0., 0., 0.)])
        frame=pd.DataFrame([obj(1,'car',5),obj(2,'truck',-5),obj(3,'pedestrian',10),
                            obj(4,'pedestrian',11),obj(5,'pedestrian',-10)])
        counts, poses, shadows=spatial.work(frame)
        self.assertEqual(int(counts[:,0].sum()),5)
        self.assertEqual(shadows[0].tolist(),[[2,1],[0,0]])
        self.assertEqual(shadows[1].tolist(),[[2,1],[1,1]])
        self.assertEqual(poses[0,0].tolist(),[1.,.2,.4,5.])
        empty=spatial.work(pd.DataFrame(columns=frame.columns))
        self.assertTrue(all(not array.any() for array in empty))


if __name__=='__main__':unittest.main()
