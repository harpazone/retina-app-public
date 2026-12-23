"""Check the renderer against the reference retina model (reference_retina_projection.py, a Python port of
a MATLAB retina model).

1. Placement: scene.placement() for a fish-locked ellipse reproduces ellipse_on_screen() (the reference
   model's convention), with azimuth_app = -azimuth_ref (left = negative) and orientation_app = orientation_ref - azimuth_ref.
2. Projection: the retinal area summed over rendered pixels matches retina() for the same ellipse.
Usage: python tests/validate_against_model.py
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import reference_retina_projection as RP
from retina_app import scene as S
from retina_app.render import Renderer

CASES = [  # (azimuth_ref, orientation_ref, major, minor, edge distance)  left-side stimuli, seen by the left eye
    (40, 130, 0.275, 0.0786, 0.9), (65, 155, 0.275, 0.0786, 0.9), (90, 180, 0.275, 0.0786, 0.9),
    (40, 40, 0.551, 0.157, 0.9), (113, 203, 0.551, 0.157, 0.9), (60, 0, 0.2, 0.2, 0.5)]

if __name__ == '__main__':
    worst = worst_dc = 0
    for azr, orr, M, m, d in CASES:
        P_ref, Q_ref, dA = RP.ellipse_on_screen(azr, orr, M, m, d)
        st = S.new_stimulus('ellipse')
        st.update(major_cm=M, minor_cm=m, on=[], path=[{'t': 0, 'azimuth_deg': -azr, 'distance_cm': d,
                                                       'orientation_deg': orr - azr}])
        c, ang, a, b = S.placement(st, 0)
        P_app = S.outline(c, ang, a, b, 720)
        dc = np.linalg.norm(c - P_ref[:-1].mean(0))      # outline: evenly spaced, last point = first, so its mean is the centre
        ref = RP.retina(P_ref, Q_ref, dA, 'L')
        sc = S.default_scene(); sc['stimuli'] = [st]; sc['view']['pixels'] = 801
        sc['rig']['arena_diameter_cm'] = 100
        ar = Renderer(ss=1).render(sc, 0)['area'][('ellipse', 'L')]
        err = ar / ref['area_um2'] - 1
        worst = max(worst, abs(err)); worst_dc = max(worst_dc, dc)
        print('az %3d ori %3d %.3fx%.3f: centre offset %.1e cm | area app %7.0f  model %7.0f um2  (%+.2f%%)'
              % (azr, orr, M, m, dc, ar, ref['area_um2'], 100 * err))
    print('worst area difference %.2f%%' % (100 * worst))
    assert worst_dc < 1e-5, 'stimulus centre differs from the reference by %.1e cm' % worst_dc
    assert worst < 0.025, 'retinal area differs from the reference by %.2f%%' % (100 * worst)
