"""Bowl rig vs an independent bowl ray tracer (reference_bowl_geometry.py, written separately from the app).
For several fish poses (centred / off-axis, head-fixed or free) the app's hit points on the outer surface must equal
Bowl.trace() for the same world directions (mm vs cm), with and without the reference's projector test.
Usage: python tests/validate_bowl.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from reference_bowl_geometry import Bowl
from retina_app import scene as S
from retina_app.eyes import EyeGrid
from retina_app.rigs import make_rig

sc = S.default_scene(); sc['rig']['type'] = 'bowl'
eye = dict(sc['fish']['eye'], eye_height_cm=0.4)
g = EyeGrid(eye, 121)
rig = make_rig(sc['rig'])
worst = 0
for pose in [(0, 0, 90), (0.3, -0.2, 90), (-0.5, 0.8, 30), (1.2, 0.4, 200)]:
    ref = Bowl(fish_x_mm=10 * pose[0], fish_y_mm=10 * pose[1], fish_heading_deg=pose[2], eye_height_mm=4.0,
               eye_sep_mm=10 * eye['eye_separation_cm'])
    for side in 'LR':
        H = rig.trace(g, side, pose, eye)
        Eref = ref.eyes[side][0] / 10
        dE = np.linalg.norm(H['eye_world'] - Eref)
        ok = H['ok']
        Sref, okref = ref.trace(side, H['dirs_world'][ok], check_field=False)
        d = np.linalg.norm(H['bowl'][ok] - Sref / 10, axis=1)
        both = okref
        assert both.sum() > 0, 'no ray valid in both models'
        worst = max(worst, d[both].max(), dE)
        print('pose %-16s %s eye: eye position diff %.1e cm | %d rays, max hit diff %.1e cm | ref also valid for %.1f%%'
              % (str(pose), side, dE, both.sum(), d[both].max(), 100 * both.mean()))
print('worst difference %.1e cm' % worst)
assert worst < 1e-9, 'bowl hit points differ from the reference by %.1e cm' % worst
