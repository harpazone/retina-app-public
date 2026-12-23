"""Example scenes for the wall rigs: a fish in the middle of a 2 cm-radius cylinder, and a fish 2 cm from a flat
side screen, the fish at mid height of the 10 cm wall. Writes examples/cylinder_center.json and examples/flat_screen.json (and, with an output folder, a PDF
frame of each).
Usage: python examples/make_wall_examples.py [out folder for PDFs]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S
from retina_app.render import export_pdf


def stim(shape, frame, name, path, **kw):
    s = S.new_stimulus(shape, frame=frame, name=name)
    s.update(on=[], path=path, **kw)
    return s


# ---- cylinder, r = 2 cm, fish at the centre facing +y (cyl_az 90 = straight ahead)
sc = S.default_scene()
sc['name'] = 'cylinder r = 2 cm, fish at the centre'
sc['rig'].update(type='cylinder', cyl_inner_radius_cm=2.0, cyl_wall_cm=0.1, cyl_height_cm=10.0, refraction=True)
sc['fish']['eye']['eye_height_cm'] = 5.0          # mid height of the 10 cm wall
sc['view']['topview_halfwidth_cm'] = 2.4
sc['stimuli'] = [
    stim('dot', 'cylinder', 'dot 3 mm, around the left side', diameter_cm=0.3,
         path=[{'t': 0, 'cyl_az_deg': 100, 'height_cm': 5.0, 'angle_deg': 0},
               {'t': 8, 'cyl_az_deg': 240, 'height_cm': 5.0, 'angle_deg': 0}]),
    stim('ellipse', 'cylinder', 'vertical bar, front right', major_cm=1.0, minor_cm=0.15,
         path=[{'t': 0, 'cyl_az_deg': 45, 'height_cm': 5.0, 'angle_deg': 90}]),
    stim('dot', 'cylinder', 'dot 5 mm, rising on the right', diameter_cm=0.5,
         path=[{'t': 0, 'cyl_az_deg': -20, 'height_cm': 3.0, 'angle_deg': 0},
               {'t': 8, 'cyl_az_deg': -20, 'height_cm': 7.0, 'angle_deg': 0}]),
]
S.save_scene(sc, os.path.join(HERE, 'cylinder_center.json'))
cyl = sc

# ---- flat screen 2 cm in front of the fish (screen direction 90 = +y = ahead of a fish at the centre, heading 90)
sc = S.default_scene()
sc['name'] = 'flat screen 2 cm ahead'
sc['rig'].update(type='screen', screen_distance_cm=2.0, screen_az_deg=90.0, screen_wall_cm=0.1, screen_width_cm=20.0,
                 screen_height_cm=10.0, refraction=True)
sc['fish']['eye']['eye_height_cm'] = 5.0          # mid height of the 10 cm wall
sc['view']['topview_halfwidth_cm'] = 2.6
sc['stimuli'] = [
    stim('dot', 'screen', 'dot 3 mm, left to right', diameter_cm=0.3,
         path=[{'t': 0, 'screen_x_cm': -4.0, 'height_cm': 5.0, 'angle_deg': 0},
               {'t': 8, 'screen_x_cm': 4.0, 'height_cm': 5.0, 'angle_deg': 0}]),
    stim('ellipse', 'screen', 'horizontal ellipse, high', major_cm=0.8, minor_cm=0.25,
         path=[{'t': 0, 'screen_x_cm': -1.0, 'height_cm': 6.1, 'angle_deg': 0}]),
]
S.save_scene(sc, os.path.join(HERE, 'flat_screen.json'))

if len(sys.argv) > 1:
    os.makedirs(sys.argv[1], exist_ok=True)
    for s, t, tag in ((cyl, 2.0, 'cylinder_center'), (sc, 2.0, 'flat_screen')):
        p = os.path.join(sys.argv[1], '%s_t%.1f.pdf' % (tag, t))
        export_pdf(s, t, p); print(p)
