"""Write example scenes into examples/.
arc_two_sizes_inward_left.json: two ellipses of different sizes moving along an arc, left side, both ellipses moving inward
(nasal 5 deg 40 -> 70, rear 10 deg 128 -> 98), long axis tangent to the arc, nearest edge 0.9 cm, bout-like motion
(7 steps of 0.2 s smoothstep moves, holds between), shown 2.8-5.4 s of an 8.2 s trial."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S

ISI, MOVE, N, STEP = 2.8, 2.6, 7, 0.2
HOLD = MOVE / N - STEP


def bout_path(a0, a1, sub=4):
    """keyframes (t, azimuth) of a bout-like progression (steps with holds); smoothstep sampled at `sub` points per move."""
    keys, per = [(ISI, a0)], STEP + HOLD
    for i in range(N):
        t0 = ISI + i * per + HOLD / 2
        for j in range(sub + 1):
            x = j / sub
            keys.append((t0 + x * STEP, a0 + (a1 - a0) * (i + x * x * (3 - 2 * x)) / N))
    keys.append((ISI + MOVE, a1))
    return keys


def ellipse(name, a0, a1, major, minor):
    st = S.new_stimulus('ellipse', name=name)
    st.update(major_cm=major, minor_cm=minor, on=[[ISI, ISI + MOVE]], distance_to='edge',
              path=[{'t': round(t, 4), 'azimuth_deg': -a, 'distance_cm': 0.9, 'orientation_deg': 90.0} for t, a in bout_path(a0, a1)])
    return st


sc = S.default_scene()
sc.update(name='arc two sizes, inward, left', duration_s=2 * ISI + MOVE, fps=30)
sc['stimuli'] = [ellipse('nasal 5deg', 40, 70, 0.275, 0.0786), ellipse('rear 10deg', 128, 98, 0.551, 0.157)]
S.save_scene(sc, os.path.join(HERE, 'arc_two_sizes_inward_left.json'))
print('written')

# ---- bowl (59 mm): head-fixed fish at the centre, eye 4 mm above the floor
def bowl_stim(shape, name, keys, **size):
    st = S.new_stimulus(shape, frame='bowl', name=name)
    st.update(on=[], path=[dict(zip(('t', 'bowl_az_deg', 'height_cm', 'angle_deg'), k)) for k in keys], **size)
    return st


sc = S.default_scene()
sc.update(name='bowl, head-fixed', duration_s=6.0, fps=30)
sc['rig']['type'] = 'bowl'
sc['fish']['eye']['eye_height_cm'] = 0.4
sc['view']['topview_halfwidth_cm'] = 3.2
sc['stimuli'] = [bowl_stim('dot', 'dot 3 mm, around the left side', [(0, 120, 1.2, 0), (6, 250, 1.2, 0)], diameter_cm=0.3),
                 bowl_stim('ellipse', 'ellipse, front right, high', [(0, 60, 2.2, 0)], major_cm=0.8, minor_cm=0.25),
                 bowl_stim('dot', 'dot, low, rising', [(0, 330, 0.3, 0), (6, 330, 2.4, 0)], diameter_cm=0.3)]
S.save_scene(sc, os.path.join(HERE, 'bowl_head_fixed.json'))

# ---- same stimuli, free-swimming fish: slow circle of 8 mm radius around the bowl axis
T = np.linspace(0, 6, 61)
ang = np.radians(90 + 60 * T)
sc['name'] = 'bowl, free swimming'
sc['fish']['trajectory'] = {'t': T.tolist(), 'x_cm': (0.8 * np.cos(ang)).tolist(), 'y_cm': (0.8 * np.sin(ang)).tolist(),
                            'heading_deg': (np.degrees(ang) + 90).tolist()}
S.save_scene(sc, os.path.join(HERE, 'bowl_free_swimming.json'))
print('bowl examples written')

# ---- three fish from a trajectory CSV (synthetic, bout-like): fish 1 = observer, fish 2 / 3 = stimuli
def bouts(T, period=0.8, dur=0.2):
    """speed profile: one smooth bout every `period` s (area 1 per bout)"""
    ph = (T % period) / dur
    return np.where(ph < 1, np.sin(np.pi * np.clip(ph, 0, 1)) ** 2, 0) * 2 / dur


def from_path(T, P):
    """Path points (n, 2) re-timed by the bout speed profile -> x, y, heading (direction of motion)."""
    s = np.cumsum(bouts(T)); s = s / s[-1]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; d = d / d[-1]
    x, y = np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])
    seg = np.arctan2(np.interp(np.clip(s + 0.01, 0, 1), d, P[:, 1]) - np.interp(s, d, P[:, 1]),
                     np.interp(np.clip(s + 0.01, 0, 1), d, P[:, 0]) - np.interp(s, d, P[:, 0]))
    return x, y, np.degrees(np.unwrap(seg))


T = np.round(np.arange(0, 10 + 1e-9, 1 / 30), 4)
u = np.linspace(0, 1, 200)
paths = {1: np.column_stack([0.3 * np.sin(2 * np.pi * u), -1.0 + 2.0 * u]),                  # observer: slow, wiggly, +y
         2: np.column_stack([-0.9 + 0.2 * np.sin(3 * np.pi * u), -2.2 + 4.6 * u]),           # passes on the left
         3: np.column_stack([1.8 - 2.2 * u + 1.6 * u ** 2, 2.4 - 2.6 * u - 0.8 * u ** 2])}   # front right, approaches, veers
rows = []
for i, P in paths.items():
    x, y, h = from_path(T, P)
    rows += [(t, i, a, b, c) for t, a, b, c in zip(T, x, y, h)]
with open(os.path.join(HERE, 'three_fish.csv'), 'w') as f:
    f.write('t,fish,x_cm,y_cm,heading_deg\n')
    f.writelines('%.4f,%d,%.4f,%.4f,%.2f\n' % r for r in rows)
sc = S.default_scene()
sc.update(name='three fish (fish 1 observes)', duration_s=10.0, fps=30)
sc['view']['topview_halfwidth_cm'] = 2.0
S.import_fish_csv(sc, os.path.join(HERE, 'three_fish.csv'), observer=1)
sc['stimuli'][1]['color'] = 0.3
S.save_scene(sc, os.path.join(HERE, 'three_fish.json'))
print('three-fish example written')

# ---- the same three fish as a MATLAB tracking file: n fish x t samples, cm from the arena centre, heading in deg
# from north (+y), clockwise; fish 2 has a 0.5 s tracking gap (NaN). Import with File > Import fish trajectories.
import scipy.io as sio
F = S.read_fish_csv(os.path.join(HERE, 'three_fish.csv'))
X = np.array([F[i]['x_cm'] for i in sorted(F)]); Y = np.array([F[i]['y_cm'] for i in sorted(F)])
H = (90.0 - np.array([F[i]['heading_deg'] for i in sorted(F)])) % 360
X[1, 150:165] = np.nan
sio.savemat(os.path.join(HERE, 'three_fish_tracks.mat'), {'x': X, 'y': Y, 'heading': H, 'fps': 30.0})
print('three_fish_tracks.mat written', X.shape)
