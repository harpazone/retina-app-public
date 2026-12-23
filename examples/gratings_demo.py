"""Black / white gratings moving over the whole screen for the whole movie, on three rigs, rendered in parallel.

  cylinder (r = 2 cm, fish at the centre, mid height): sideways (left -> right) and downward
  flat screen (2 cm ahead, fish at mid height):        sideways (left -> right) and downward
  bottom projection (eye 0.3 cm above the screen):      sideways (left -> right) and forward (tail -> head, the
                                                       classic forward OMR stimulus; "downward" has no meaning there)
Wall gratings: period ~20 deg at the wall (cylinder 2 pi Ro / 18 = 0.733 cm, screen 0.75 cm); bottom: 1 cm.
Speed: one period per second (1 Hz). Field view (up = up), 30 fps.
Usage: python examples/gratings_demo.py <out folder> [--seconds 10] [--workers n] [--only rig_motion ...] [--retina]"""
import argparse, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')        # one thread per worker process: the workers share the cores
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S

_W = {}
MOVIES = ['cylinder_sideways', 'cylinder_downward', 'screen_sideways', 'screen_downward', 'bottom_sideways',
          'bottom_forward']


def scene(name, seconds, retina):
    rig, motion = name.split('_')
    sc = S.default_scene()
    sc['duration_s'], sc['fps'] = seconds, 30
    sc['view']['retina_orientation'] = retina
    sc['view']['pixels'] = 601
    g = S.new_stimulus('grating', frame={'cylinder': 'cylinder', 'screen': 'screen', 'bottom': 'arena'}[rig], name='grating')
    g['on'] = []
    if rig == 'cylinder':
        sc['rig'].update(type='cylinder', cyl_inner_radius_cm=2.0, cyl_wall_cm=0.1, cyl_height_cm=10.0, refraction=True)
        sc['fish']['eye']['eye_height_cm'] = 5.0
        sc['view']['topview_halfwidth_cm'] = 2.4
        per = 2 * np.pi * 2.1 / 18
        g['path'] = [{'t': 0, 'cyl_az_deg': 270.0, 'height_cm': 5.0, 'angle_deg': 180.0 if motion == 'sideways' else -90.0}]
        title = 'cylinder r = 2 cm'
    elif rig == 'screen':
        sc['rig'].update(type='screen', screen_distance_cm=2.0, screen_az_deg=90.0, screen_wall_cm=0.1,
                         screen_width_cm=20.0, screen_height_cm=10.0, refraction=True)
        sc['fish']['eye']['eye_height_cm'] = 5.0
        sc['view']['topview_halfwidth_cm'] = 2.6
        per = 0.75
        g['path'] = [{'t': 0, 'screen_x_cm': 0.0, 'height_cm': 5.0, 'angle_deg': 0.0 if motion == 'sideways' else -90.0}]
        title = 'flat screen 2 cm ahead'
    else:
        sc['rig'].update(type='bottom', arena_diameter_cm=9.5)
        sc['fish']['eye']['eye_height_cm'] = 0.3
        sc['view']['topview_halfwidth_cm'] = 1.5
        per = 1.0
        g['path'] = [{'t': 0, 'x_cm': 0.0, 'y_cm': 0.0, 'angle_deg': 0.0 if motion == 'sideways' else 90.0}]
        title = 'bottom projection'
    g.update(period_cm=round(per, 4), speed_cm_s=round(per, 4), color=0.0)
    sc['stimuli'] = [g]
    sc['name'] = '%s, grating moving %s (period %.2f cm, 1 Hz)' % (
        title, {'sideways': 'left to right', 'downward': 'down', 'forward': 'tail to head'}[motion], per)
    return sc


def _init():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from retina_app.render import Renderer, FrameFigure
    _W['R'], _W['F'] = Renderer(), FrameFigure(dpi=240)
    _W['C'] = FigureCanvasAgg(_W['F'].fig)


def _frame(job):
    sc, t = job
    fr = _W['R'].render(sc, t)
    fr['area'] = {}
    _W['F'].draw(sc, fr, t)
    _W['C'].draw()
    return np.asarray(_W['C'].buffer_rgba())[..., :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--only', nargs='*'); ap.add_argument('--retina', action='store_true')
    a = ap.parse_args()
    if a.seconds > 120:
        sys.exit('movies longer than 2 min are not rendered')
    import imageio, multiprocessing as mp
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with mp.Pool(a.workers, initializer=_init) as pool:
        for name in (a.only or MOVIES):
            sc = scene(name, a.seconds, a.retina)
            T = np.arange(int(round(a.seconds * 30))) / 30.0
            p = os.path.join(a.out, 'grating_%s%s.mp4' % (name, '_retina' if a.retina else ''))
            w = imageio.get_writer(p, fps=30, codec='libx264', quality=8, macro_block_size=16)
            try:
                for img in pool.imap(_frame, ((sc, t) for t in T), chunksize=2):
                    w.append_data(img)
            finally:
                w.close()
            print('%s  (%.0f s so far)' % (p, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
