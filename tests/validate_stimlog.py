"""Stimulus log: write -> load_stimlog -> render must give the same retina images as scenes built by hand from the
logged rows (fixed fish at the logged pose, each visible stimulus at its logged place; nothing where visible = 0).

1. synthetic log: units = arena_radius, angles north_cw, a dot, a bar and a fish stimulus, a logging gap, a hidden
   stretch, observer logged at its centroid;
2. examples/stimlog_example_trial.csv (a logged virtual-reality trial), 40 random rows.
"""
import os, sys, copy, math, random, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from retina_app import scene as S
from retina_app.render import Renderer
from retina_app.stimlog import StimLog, read_stimlog, load_stimlog

HERE = os.path.dirname(os.path.abspath(__file__))


def by_hand(sc, meta, rows, t_abs, t0):
    """Scene with the fish fixed at the logged observer sample and each stimulus visible at t_abs at its logged place."""
    k = meta['arena_diameter_cm'] / 2 if meta['units'] == 'arena_radius' else 1.0
    ang = (lambda a: 90 - a) if meta['angle_convention'] == 'north_cw' else (lambda a: a)
    s = copy.deepcopy(sc)
    s['stimuli'] = []
    o = [r for r in rows['observer'] if abs(r['t'] - t_abs) < 1e-9][0]
    op = meta['observer_point']
    frac = S.EYE_FRAC if op == 'eyes' else S.FISH_CENTROID if op == 'centroid' else float(op)
    L = meta['observer_body_length_cm']
    h = ang(o['angle'])
    d = (frac - S.EYE_FRAC) * L
    s['fish']['trajectory'] = None
    s['fish']['pose'] = {'x_cm': o['x'] * k + d * math.cos(math.radians(h)),
                         'y_cm': o['y'] * k + d * math.sin(math.radians(h)), 'heading_deg': h}
    for sid, R in rows.items():
        if sid == 'observer':
            continue
        r = [r for r in R if abs(r['t'] - t_abs) < 1e-9]
        if not r or not r[0]['visible']:
            continue
        r = r[0]
        st = S.new_stimulus(r['shape'], frame='arena', name=sid)
        st.update(on=[], color=r['color'], distance_to='center',
                  path=[{'t': 0.0, 'x_cm': r['x'] * k, 'y_cm': r['y'] * k, 'angle_deg': ang(r['angle'])}])
        if r['shape'] == 'dot':
            st['diameter_cm'] = r['major'] * k
        elif r['shape'] == 'fish':
            st.update(body_length_cm=r['major'] * k, body_width_cm=r['minor'] * k, anchor_frac=meta['fish_point'])
        else:
            st.update(major_cm=r['major'] * k, minor_cm=r['minor'] * k)
        s['stimuli'].append(st)
    return s


def compare(path, times, label):
    meta, rows = read_stimlog(path)
    sc = load_stimlog(path)
    sc['view']['pixels'] = 241
    t0 = min(R[0]['t'] for R in rows.values())
    worst, n_vis = 0.0, 0
    for t_abs in times:
        a = Renderer().render(sc, t_abs - t0)
        b = Renderer().render(by_hand(sc, meta, rows, t_abs, t0), 0.0)
        for side in ('L', 'R'):
            A, B = np.nan_to_num(np.asarray(a[side], float), nan=-1.0), np.nan_to_num(np.asarray(b[side], float), nan=-1.0)
            diff = np.mean(np.abs(A - B) > 1e-6)
            worst = max(worst, diff)
        n_vis += sum(1 for sid, R in rows.items() if sid != 'observer'
                     for r in R if abs(r['t'] - t_abs) < 1e-9 and r['visible'])
    print('%s: %d times, %d visible stimuli, worst fraction of differing pixels %.2e' % (label, len(times), n_vis, worst))
    return worst


def synthetic(path):
    R = 3.25
    with StimLog(path, arena_diameter_cm=2 * R, units='arena_radius', angle_convention='north_cw',
                 observer_point='centroid', observer_body_length_cm=0.45) as log:
        for j in range(270):                                  # 3 s at 90 Hz
            t = 10.0 + j / 90.0
            hx, hy, hh = 0.1 * math.sin(t), 0.05 * t - 0.5, 20 * math.sin(2 * t)   # arena radii, compass degrees
            log.observer(t, hx, hy, hh)
            if not (100 <= j < 130):                          # logging gap of 1/3 s
                log.stim(t, 'dot', 'dot', hx + 0.25, hy + 0.1 * math.cos(3 * t), 0, 0.05)
            log.stim(t, 'bar', 'bar', hx - 0.3, hy, 30 * t, 0.4, 0.04, visible=not (150 <= j < 200))
            log.stim(t, 'neighbour', 'fish', hx, hy + 0.35, 90 + 40 * math.sin(t), 0.15, 0.03, color=0.2)
    return path


if __name__ == '__main__':
    random.seed(1)
    tmp = os.path.join(tempfile.mkdtemp(), 'synthetic_stimlog.csv')
    synthetic(tmp)
    meta, rows = read_stimlog(tmp)
    ts = [r['t'] for r in rows['observer']]
    sel = [ts[i] for i in (0, 50, 99, 100, 115, 129, 130, 160, 199, 200, 269)] + random.sample(ts, 9)
    w1 = compare(tmp, sel, 'synthetic log')
    sc = load_stimlog(tmp)
    on = {st['name']: st['on'] for st in sc['stimuli']}
    print('  dot on:', [[round(a, 3), round(b, 3)] for a, b in on['dot']], ' bar on:', [[round(a, 3), round(b, 3)] for a, b in on['bar']])
    ex = os.path.join(HERE, '..', 'examples', 'stimlog_example_trial.csv')
    w2 = 0.0
    if os.path.exists(ex):
        meta, rows = read_stimlog(ex)
        vis = [r['t'] for r in rows['left ellipse'] if r['visible']] + [r['t'] for r in rows['right ellipse'] if r['visible']]
        allt = [r['t'] for r in rows['observer']]
        w2 = compare(ex, random.sample(vis, 30) + random.sample(allt, 10), 'example trial')
    ok = w1 < 1e-3 and w2 < 1e-3
    print('stimulus log test %s' % ('passed' if ok else 'FAILED'))
    sys.exit(0 if ok else 1)
