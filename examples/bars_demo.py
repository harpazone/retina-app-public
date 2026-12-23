"""Sideways- and downward-moving bars on the cylinder (r = 2 cm) and the flat screen (2 cm ahead), fish at mid
height (eye 5 cm above the floor of a 10 cm wall), facing the middle of the screen.

  sideways: vertical bar 0.3 x 6 cm (centred at eye height) sweeping left -> right in front of the fish
            (cylinder: 150 -> 30 deg around the axis = 60 deg left -> 60 deg right of ahead; screen: x -3.5 -> +3.5 cm)
  downward: horizontal bar 6 x 0.3 cm (centred ahead) moving from 2.5 cm above to 2.5 cm below eye height

Writes a summary PDF (each bar at 7 times, colour = time, both eyes, visual-field view) and, with --mp4, one movie
per rig x bar.
Usage: python examples/bars_demo.py <out folder> [--mp4]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S
from retina_app.render import Renderer, export_mp4
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

DUR = 6.0
EYE_Z = 5.0


def scene(rig, bar):
    sc = S.default_scene()
    sc['duration_s'], sc['fps'] = DUR, 30
    sc['fish']['eye']['eye_height_cm'] = EYE_Z
    if rig == 'cylinder':
        sc['rig'].update(type='cylinder', cyl_inner_radius_cm=2.0, cyl_wall_cm=0.1, cyl_height_cm=10.0, refraction=True)
        sc['view']['topview_halfwidth_cm'] = 2.4
        k, a0, a1, mid = 'cyl_az_deg', 150.0, 30.0, 90.0
    else:
        sc['rig'].update(type='screen', screen_distance_cm=2.0, screen_az_deg=90.0, screen_wall_cm=0.1,
                         screen_width_cm=20.0, screen_height_cm=10.0, refraction=True)
        sc['view']['topview_halfwidth_cm'] = 2.6
        k, a0, a1, mid = 'screen_x_cm', -3.5, 3.5, 0.0
    st = S.new_stimulus('bar', frame=rig, name='bar')
    if bar == 'sideways':
        st.update(on=[], major_cm=6.0, minor_cm=0.3,
                  path=[{'t': 0, k: a0, 'height_cm': EYE_Z, 'angle_deg': 90},
                        {'t': DUR, k: a1, 'height_cm': EYE_Z, 'angle_deg': 90}])
    else:
        st.update(on=[], major_cm=6.0, minor_cm=0.3,
                  path=[{'t': 0, k: mid, 'height_cm': EYE_Z + 2.5, 'angle_deg': 0},
                        {'t': DUR, k: mid, 'height_cm': EYE_Z - 2.5, 'angle_deg': 0}])
    sc['stimuli'] = [st]
    sc['name'] = '%s, %s bar' % ('cylinder r = 2 cm' if rig == 'cylinder' else 'flat screen 2 cm ahead', bar)
    sc['view']['retina_orientation'] = False
    return sc


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    R = Renderer()
    times = np.linspace(0, DUR, 7)
    cols = plt.cm.viridis(np.linspace(0, 0.95, len(times)))[:, :3]
    combos = [(r, b) for r in ('cylinder', 'screen') for b in ('sideways', 'downward')]
    fig, axs = plt.subplots(len(combos), 2, figsize=(4.6, 2.2 * len(combos)))
    fig.subplots_adjust(left=0.12, right=0.86, top=0.95, bottom=0.02, hspace=0.25, wspace=0.12)
    for row, (rig, bar) in enumerate(combos):
        sc = scene(rig, bar)
        sc['view']['pixels'] = 401
        frs = [R.render(sc, t) for t in times]
        for j, side in enumerate('LR'):
            a = axs[row, j]
            base = frs[0][side]
            img = np.ones(base.shape + (3,))
            img[np.isnan(base)] = (0.80, 0.84, 0.90)
            for fr, c in zip(frs, cols):
                img[fr[side] == 0.0] = c
            img[~frs[0]['disc']] = 1.0
            a.imshow(img, extent=[-1, 1, -1, 1], interpolation='nearest')
            a.add_patch(Circle((0, 0), 1, fill=False, ec='#3b6fb6' if side == 'L' else '#d2691e', lw=1))
            a.axhline(0, color='0.5', lw=0.4, ls=':')
            a.text(0, 1.05, 'dorsal field', ha='center', va='bottom', fontsize=6)
            a.text(-1.05 if side == 'L' else 1.05, 0, 'temporal', rotation=90, ha='right' if side == 'L' else 'left',
                   va='center', fontsize=6)
            a.text(1.05 if side == 'L' else -1.05, 0, 'nasal', rotation=90, ha='left' if side == 'L' else 'right',
                   va='center', fontsize=6)
            a.set_xlim(-1.2, 1.2); a.set_ylim(-1.15, 1.2); a.set_aspect('equal'); a.axis('off')
            a.set_title('%s eye' % ('left' if side == 'L' else 'right'), fontsize=7)
        axs[row, 0].text(-1.45, 0, sc['name'].replace(', ', '\n'), rotation=90, ha='center', va='center', fontsize=7)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(0, DUR / 0.95))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.89, 0.42, 0.02, 0.16])); cb.set_label('time (s)', fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.suptitle('Moving bars, fish at mid height (visual field, not inverted)', fontsize=8, y=0.99)
    p = os.path.join(out, 'bars_cylinder_screen_summary.pdf')
    fig.savefig(p); print(p)
    if '--mp4' in sys.argv:
        for rig, bar in combos:
            sc = scene(rig, bar)
            p = os.path.join(out, 'bars_%s_%s.mp4' % (rig, bar))
            export_mp4(sc, p); print(p, flush=True)


if __name__ == '__main__':
    main()
