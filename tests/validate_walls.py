"""Cylinder and flat-screen rigs against closed-form geometry (straight rays, no refraction).

A small dot is placed where an eye's axis meets the wall, at eye height. It must appear at the centre of that eye's
disc, and its retinal area must match the solid angle of a small disc seen at that distance and tilt:
  Omega = pi r^2 cos(theta) / D^2   (D = eye-to-dot distance, theta = angle between the line of sight and the
                                       wall normal; exact enough for r << D)
Refraction on: the dot stays at the disc centre on the cylinder (the axis ray hits the wall at normal incidence
in the horizontal plane only if the eye were on the axis, so a small shift is allowed) and areas change by a few %.
Run: python tests/validate_walls.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from retina_app import scene as S
from retina_app.render import Renderer
from retina_app.eyes import eye_frame
from retina_app.rigs import make_rig, fish_to_arena

R = Renderer(ss=2)
worst = 0.0


def check(sc, side, label, expect_area, expect_centre=True):
    global worst
    sc['view']['pixels'] = 801
    fr = R.render(sc, 0.0)
    a = fr['area'].get(('dot', side), 0.0)
    img = fr[side]
    yy, xx = np.nonzero(img == 0.0)
    n = img.shape[0]
    off = np.hypot(xx.mean() - (n - 1) / 2, yy.mean() - (n - 1) / 2) / ((n - 1) / 2) * sc['fish']['eye']['eye_field_deg'] / 2
    err = a / expect_area - 1
    worst = max(worst, abs(err))
    print('%-46s area %8.0f um2, expected %8.0f (%+.2f%%); centre %.2f deg from the eye axis'
          % (label, a, expect_area, 100 * err, off))
    if expect_centre:
        assert off < 0.5, off


def base(rig_type, refraction=False):
    sc = S.default_scene()
    sc['rig']['type'] = rig_type
    sc['rig']['refraction'] = refraction
    sc['fish']['eye']['eye_height_cm'] = 0.4
    return sc


for side in 'LR':
    eye = S.default_scene()['fish']['eye']; eye['eye_height_cm'] = 0.4
    E, ax, _, _ = eye_frame(side, eye)
    # ---- cylinder: where the eye axis meets the outer wall
    sc = base('cylinder')
    rig = make_rig(sc['rig'])
    pose = (0.0, 0.0, 90.0)
    Ex, Ey = fish_to_arena(pose, E[0], E[1])
    Ax, Ay = fish_to_arena((0, 0, 90.0), ax[0], ax[1])
    o, d = np.array([Ex, Ey]), np.array([Ax, Ay])
    b, c = o @ d, o @ o - rig.Ro ** 2
    tt = -b + np.sqrt(b * b - c)
    P = o + tt * d
    az = np.degrees(np.arctan2(P[1], P[0]))
    dot = S.new_stimulus('dot', frame='cylinder', name='dot')
    dot.update(on=[], diameter_cm=0.1, path=[{'t': 0, 'cyl_az_deg': az, 'height_cm': 0.4, 'angle_deg': 0}])
    sc['stimuli'] = [dot]
    cos_t = abs(d @ (P / np.linalg.norm(P)))
    expect = np.pi * 0.05 ** 2 * cos_t / tt ** 2 * (sc['fish']['eye']['eye_radius_um']) ** 2
    check(sc, side, 'cylinder r=2, %s eye axis' % side, expect)
    sc['rig']['refraction'] = True
    check(sc, side, 'cylinder r=2, %s eye axis, refraction' % side, expect, expect_centre=False)

    # ---- flat screen 2 cm ahead: where the eye axis meets the screen's outer surface (only if it does)
    sc = base('screen')
    sc['rig']['screen_az_deg'] = 0.0 if side == 'R' else 180.0       # screen to the side the eye looks at
    rig = make_rig(sc['rig'])
    Ev = np.array([Ex, Ey, 0.4]); Av = np.array([Ax, Ay, 0.0])
    tt = (rig.do - Ev @ rig.n) / (Av @ rig.n)
    P = Ev + tt * Av
    dot = S.new_stimulus('dot', frame='screen', name='dot')
    dot.update(on=[], diameter_cm=0.1, path=[{'t': 0, 'screen_x_cm': float(P @ rig.u), 'height_cm': 0.4, 'angle_deg': 0}])
    sc['stimuli'] = [dot]
    expect = np.pi * 0.05 ** 2 * abs(Av @ rig.n) / tt ** 2 * (sc['fish']['eye']['eye_radius_um']) ** 2
    check(sc, side, 'flat screen 2 cm to the %s, eye axis' % ('right' if side == 'R' else 'left'), expect)
    sc['rig']['refraction'] = True
    check(sc, side, 'flat screen, refraction', expect, expect_centre=False)

print('worst area difference (straight rays and refraction) %.1f%%' % (100 * worst))
assert worst < 0.03, 'retinal area differs from the closed-form value by %.1f%%' % (100 * worst)
