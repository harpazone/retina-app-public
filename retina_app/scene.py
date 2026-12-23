"""Scene = rig + fish + stimuli, stored as JSON. Also stimulus placement over time.

Conventions
-----------
Arena frame: x, y in cm, arena centre at (0, 0). Fish heading_deg = direction the fish faces, counter-clockwise
from arena +x (90 = facing +y).
Fish frame: see eyes.py (+y ahead, +x right).

Stimulus "frame":
  "fish"  : locked to the fish. Path keys: azimuth_deg (0 = straight ahead, + right, - left), distance_cm,
            orientation_deg (long axis relative to the radial line from the fish: 0 = pointing at the fish,
            90 = tangential). distance_to = "edge" (nearest edge to the fish origin, the default) or
            "center".
  "arena" : fixed on the screen. Path keys: x_cm, y_cm, angle_deg (long axis, counter-clockwise from arena +x).
  "bowl"  : drawn on the bowl's outer surface (bowl rig). Path keys: bowl_az_deg (around the bowl axis, ccw from +x;
            90 = the direction a fish with heading 90 faces), height_cm (above the bowl's lowest outer point;
            rim = outer radius), angle_deg (long axis vs horizontal on the surface: 0 along the rim, 90 up toward
            the rim). Sizes are lengths along the surface.
  "cylinder": on the cylinder wall's outer surface (cylinder rig). Path keys: cyl_az_deg (around the axis, ccw from
            +x; 90 = ahead of a fish at the centre with heading 90), height_cm (above the floor), angle_deg (long axis:
            0 horizontal, 90 vertical). Sizes are lengths along the surface.
  "screen": on the flat screen's outer surface (screen rig). Path keys: screen_x_cm (along the screen from its
            centre, + = right as seen from the water), height_cm (above the floor), angle_deg (0 horizontal).
Frames available per rig: bottom = fish, arena; bowl = bowl; cylinder = cylinder; screen = screen; dish = arena
(fish stimuli only: real neighbours as 3D bodies in a water-filled dish, see arena3d.py).
Video (optional): scene['video'] = a camera movie of the observer, shown head-up next to the top view (video.py).
Path: list of keyframes {"t": s, ...}; values are linearly interpolated and held before the first / after the
last keyframe. "on": list of [t_start, t_end] intervals (empty / missing = always on).
Shapes: "ellipse" (major_cm, minor_cm), "bar" (rectangle: major_cm = length, minor_cm = width), "dot" (diameter_cm),
"grating" (black / white square-wave stripes over the whole screen: period_cm, speed_cm_s; the path's angle_deg is
the direction of motion, on the surface rigs 0 = horizontal (+ = ccw / right), 90 = up, -90 = down; the path point
is where a dark stripe starts at t = 0; arena frame only on the bottom rig)
"rdk" (random-dot kinematogram: n_dots dots of diameter_cm in a field major_cm x minor_cm centred on the path point,
the field's long side along the path angle = the motion direction; see rdk_dots()),
and "fish": top-view larval silhouette (body_length_cm),
long axis = heading (angle / orientation keys), anchor_frac = where the path point sits on the body, as a fraction
of the body length from the head (0 = head, 0.5 = middle). color: 0 = black ... 1 = white.
Angle keys are unwrapped before interpolation (359 -> 1 deg turns 2 deg, not 358).
Fish: anchor_frac defaults to the silhouette's centroid (FISH_CENTROID = 0.359 of the length behind the head), the
point the tracking in Harpaz et al. 2021 reports.
Fish trajectories: CSV with t, x_cm, y_cm, heading_deg (heading_deg = angle_deg) and optionally a fish column for
several fish (long format). import_fish_csv() makes one observer and fish stimuli from it.
"""
import copy, json, os
import numpy as np
from .eyes import AGE_PRESETS, EYE_KEYS
from .rigs import fish_to_arena, RIG_FRAMES

FISH_KEYS = ('azimuth_deg', 'distance_cm', 'orientation_deg')
ARENA_KEYS = ('x_cm', 'y_cm', 'angle_deg')
BOWL_KEYS = ('bowl_az_deg', 'height_cm', 'angle_deg')
CYL_KEYS = ('cyl_az_deg', 'height_cm', 'angle_deg')
SCREEN_KEYS = ('screen_x_cm', 'height_cm', 'angle_deg')


def default_scene():
    eye = {k: AGE_PRESETS['7 dpf'][k] for k in EYE_KEYS}
    return {'name': 'untitled', 'duration_s': 8.0, 'fps': 30,
            'rig': {'type': 'bottom', 'arena_diameter_cm': 9.5, 'background': 1.0,
                    'bowl_outer_diameter_cm': 5.9, 'bowl_wall_cm': 0.1, 'n_water': 1.333, 'n_wall': 1.49,
                    'refraction': True,
                    'cyl_inner_radius_cm': 2.0, 'cyl_wall_cm': 0.1, 'cyl_height_cm': 10.0,
                    'screen_distance_cm': 2.0, 'screen_az_deg': 90.0, 'screen_wall_cm': 0.1, 'screen_width_cm': 20.0,
                    'screen_height_cm': 10.0,
                    'dish_water_radius_cm': 6.3, 'dish_depth_cm': 0.8, 'dish_wall_radius_cm': 1.0, 'dish_fish_z_cm': 0.6,
                    'dish_floor': 0.7, 'dish_fish': 0.15, 'dish_reflections': True},
            'fish': {'age': '7 dpf', 'eye': eye, 'pose': {'x_cm': 0.0, 'y_cm': 0.0, 'heading_deg': 90.0},
                     'trajectory': None, 'body_length_cm': 0.5, 'body_width_cm': 0.085,
                     'track_point_frac': FISH_CENTROID},
            'view': {'retina_orientation': True, 'pixels': 241, 'export_pixels': 801, 'topview_halfwidth_cm': 1.5},
            'stimuli': [], 'video': None}


def new_stimulus(shape, frame='fish', name=None, duration=8.0):
    s = {'name': name or shape, 'shape': shape, 'frame': frame, 'color': 0.0, 'on': [[0.0, duration]],
         'distance_to': 'edge'}
    if shape == 'dot':
        s['diameter_cm'] = 0.2
    elif shape == 'fish':
        s['body_length_cm'], s['body_width_cm'], s['anchor_frac'], s['distance_to'] = 0.6, 0.1, FISH_CENTROID, 'center'
    elif shape == 'bar':
        s['major_cm'], s['minor_cm'] = 2.0, 0.2
    elif shape == 'grating':
        s['period_cm'], s['speed_cm_s'] = 1.0, 1.0
        if frame == 'bowl':                   # bars around the fish: 15 deg stripes, turning right at 30 deg/s
            s.update(geometry='drum', axis='yaw', period_deg=30.0, speed_deg_s=30.0)
    elif shape == 'rdk':
        s.update(n_dots=1000, diameter_cm=0.05, coherence=0.5, speed_cm_s=1.0, update_hz=30.0, lifetime_ms=200.0, seed=1,
                 noise='direction',
                 major_cm=10.0, minor_cm=10.0)
    else:
        s['major_cm'], s['minor_cm'] = 0.275, 0.0786
    if frame == 'fish':
        s['path'] = [{'t': 0.0, 'azimuth_deg': -60.0, 'distance_cm': 0.9, 'orientation_deg': 90.0}]
    elif frame == 'bowl':
        s['path'] = [{'t': 0.0, 'bowl_az_deg': 150.0, 'height_cm': 1.0, 'angle_deg': 0.0}]
        if shape == 'dot':
            s['diameter_cm'] = 0.3
        elif shape == 'ellipse':
            s['major_cm'], s['minor_cm'] = 0.6, 0.2
    elif frame in ('cylinder', 'screen'):
        k, v = ('cyl_az_deg', 150.0) if frame == 'cylinder' else ('screen_x_cm', 0.0)
        s['path'] = [{'t': 0.0, k: v, 'height_cm': 5.0, 'angle_deg': 0.0}]      # mid height of the default 10 cm wall
        if shape == 'dot':
            s['diameter_cm'] = 0.2
        elif shape == 'ellipse':
            s['major_cm'], s['minor_cm'] = 0.6, 0.2
        elif shape == 'bar':
            s['major_cm'], s['minor_cm'], s['path'][0]['angle_deg'] = 6.0, 0.3, 90.0
    else:
        s['path'] = [{'t': 0.0, 'x_cm': 0.0, 'y_cm': 1.0, 'angle_deg': 0.0}]
    if shape == 'rdk':                         # dot field: centre on the path point, motion along the path angle
        s['distance_to'] = 'center'
        if frame == 'fish':
            s['path'] = [{'t': 0.0, 'azimuth_deg': 0.0, 'distance_cm': 0.0, 'orientation_deg': -90.0}]   # moving right
        elif frame == 'arena':
            s['path'] = [{'t': 0.0, 'x_cm': 0.0, 'y_cm': 0.0, 'angle_deg': 0.0}]
        elif frame == 'cylinder':
            s['path'][0].update(cyl_az_deg=270.0, angle_deg=180.0)      # = moving right, seen from inside
            s['major_cm'] = round(2 * np.pi * 2.1, 3)        # all the way round (outer radius of the default cylinder)
        elif frame == 'screen':
            s['path'][0]['angle_deg'] = 0.0
            s['major_cm'] = 20.0
        if frame in ('cylinder', 'screen'):
            s['diameter_cm'] = 0.15
        if frame == 'bowl':                    # centred at the bottom, covering the whole bowl up to the rim
            s['path'][0].update(height_cm=0.0, bowl_az_deg=90.0, angle_deg=180.0)   # direction 0 = +x
            s['major_cm'] = s['minor_cm'] = 9.3     # pi x outer radius of the default 5.9 cm bowl (pole to rim x 2)
            s['diameter_cm'] = 0.1
            s.update(geometry='drum', axis='yaw', speed_deg_s=30.0, diameter_deg=3.0)   # dots around the fish
    if shape == 'grating':                     # whole-screen stripes: the path sets the motion direction (and phase)
        s['distance_to'] = 'center'
        if frame == 'fish':                    # fish-locked (closed loop): orientation 0 = moving forward, -90 = to the right
            s['path'] = [{'t': 0.0, 'azimuth_deg': 0.0, 'distance_cm': 0.0, 'orientation_deg': 0.0}]
        elif frame == 'arena':
            s['path'] = [{'t': 0.0, 'x_cm': 0.0, 'y_cm': 0.0, 'angle_deg': 0.0}]
        elif frame == 'cylinder':
            s['path'][0]['cyl_az_deg'] = 270.0  # where the stripe pattern is anchored: behind a fish with heading 90
        elif frame == 'bowl':                  # centred at the bottom of the bowl, moving toward +x
            s['path'][0].update(height_cm=0.0, bowl_az_deg=90.0, angle_deg=180.0)
    return s


CONVERT_KEEP = ('color', 'on', 'diameter_cm', 'major_cm', 'minor_cm', 'period_cm', 'duty', 'speed_cm_s', 'n_dots',
                'coherence', 'update_hz', 'lifetime_ms', 'lifetime', 'seed', 'noise')
FLOOR_FRAMES = ('fish', 'arena')


def convert_stimulus(stim, frame, heading_deg=90.0):
    """A stimulus moved to another rig's frame: the new frame's default place, with the same type, sizes, timing and
    motion settings. Moving dots take the new frame's default field (it covers that screen). Gratings and moving dots
    keep their direction as the fish sees it (rightward stays rightward; heading_deg = the fish's heading)."""
    new = new_stimulus(stim['shape'], frame=frame, name=stim['name'])
    for k in CONVERT_KEEP:
        if k in stim and not (stim['shape'] == 'rdk' and k in ('major_cm', 'minor_cm', 'diameter_cm')):
            new[k] = copy.deepcopy(stim[k])
    if stim['shape'] in ('grating', 'rdk'):               # same direction as the fish sees it
        set_motion_direction(new, direction_from_fish(direction_to_fish(stim, heading_deg), frame, heading_deg), heading_deg)
    return new


def load_scene(path):
    with open(path, encoding='utf-8-sig') as f:      # UTF-8 on every OS (Windows would read its own code page)
        sc = json.load(f)
    if not isinstance(sc, dict):
        raise ValueError('not a retina_app scene (the file must hold one JSON object)')
    base = default_scene()
    for k, v in base.items():                      # fill missing sections / keys with defaults
        if k not in sc:
            sc[k] = v
        elif isinstance(v, dict):
            if not isinstance(sc[k], dict):
                raise ValueError('scene section %r must be a JSON object, got %r' % (k, sc[k]))
            for kk, vv in v.items():
                sc[k].setdefault(kk, copy.deepcopy(vv))
    if not (isinstance(sc['fps'], (int, float)) and sc['fps'] > 0):
        raise ValueError('scene fps must be a positive number, got %r' % (sc['fps'],))
    if not isinstance(sc['stimuli'], list) or not all(isinstance(st, dict) for st in sc['stimuli']):
        raise ValueError('scene "stimuli" must be a list of JSON objects')
    for st in sc['stimuli']:
        if not st.get('path'):
            raise ValueError('stimulus %r has no path (it needs at least one keyframe)' % st.get('name', '?'))
    vid = sc.get('video') or {}
    if vid.get('path') and not os.path.isabs(vid['path']):        # movie path relative to the scene file
        vid['path'] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), vid['path'])).replace('\\', '/')
    return sc


def save_scene(sc, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(sc, f, indent=1)


def path_keys(stim):
    return {'fish': FISH_KEYS, 'arena': ARENA_KEYS, 'bowl': BOWL_KEYS, 'cylinder': CYL_KEYS,
            'screen': SCREEN_KEYS}[stim['frame']]


def frame_ok(sc, stim):
    return stim['frame'] in RIG_FRAMES[sc['rig']['type']]


ANGLE_KEYS = ('angle_deg', 'orientation_deg', 'bowl_az_deg', 'azimuth_deg', 'cyl_az_deg')


def interp(stim, t):
    P = sorted(stim['path'], key=lambda k: k['t'])
    ts = [k['t'] for k in P]
    out = {}
    for k in path_keys(stim):
        v = np.array([p[k] for p in P], float)
        if k in ANGLE_KEYS and len(v) > 1:
            v = np.degrees(np.unwrap(np.radians(v)))
        out[k] = float(np.interp(t, ts, v))
    return out


def is_on(stim, t):
    on = stim.get('on') or []
    return (not on) or any(a <= t < b for a, b in on)


def grating_phase(stim, l1, t):
    """Grating phase in cycles at local coordinate l1 (cm along the motion direction) and time t."""
    return (l1 - stim.get('speed_cm_s', 0.0) * t) / stim['period_cm']


def grating_dark(stim, l1, t):
    """Mask of local coordinates in a dark stripe: the dark stripe takes `duty` of each period (default 0.5)."""
    return np.mod(grating_phase(stim, l1, t), 1.0) < stim.get('duty', 0.5)


DRUM_AXES = {'yaw': 'turning around the fish (vertical axis)', 'pitch': 'rolling forward / back under the fish',
             'roll': 'rolling sideways under the fish'}
DRUM_SIGN = {'yaw': '+ = bars ahead move left to right', 'pitch': '+ = bars below move forward',
             'roll': '+ = bars below move left to right'}


def is_drum(stim):
    """Grating / dot field drawn around the fish (fixed angular sizes, rotating around an axis through the fish's
    head) instead of a flat sheet wrapped onto the screen."""
    return stim['shape'] in ('grating', 'rdk') and stim.get('geometry') == 'drum'


def drum_frame(stim, heading_deg):
    """(e1, e2, axis) unit vectors: angles around the axis run from e1 toward e2 (the direction of positive motion).
    yaw: from straight ahead toward the right; pitch: from straight down toward forward; roll: from straight down
    toward the right. Fixed to the fish's heading at the start."""
    h = np.radians(heading_deg)
    f = np.array([np.cos(h), np.sin(h), 0.0]); r = np.array([np.sin(h), -np.cos(h), 0.0]); u = np.array([0.0, 0.0, 1.0])
    ax = stim.get('axis', 'yaw')
    if ax == 'yaw':
        return f, r, u
    if ax == 'pitch':
        return -u, f, r
    return -u, r, f


def drum_angle_deg(stim, V, heading_deg):
    """Angle (deg) of view directions V (..., 3; from the fish's head, z up) around the axis (see drum_frame)."""
    e1, e2, _ = drum_frame(stim, heading_deg)
    return np.degrees(np.arctan2(V @ e2, V @ e1))


DRUM_FIELD = (360.0, 360.0 / np.pi)      # dots around the fish: angle around the axis (deg) x (180/pi) sin(latitude)


def drum_rdk(stim):
    """The moving-dots simulation of a dot field around the fish: a flat field of angle around the axis (360 deg) by
    (180/pi) x sin(latitude) (equal-area, so the dots are spread evenly over all directions); signal dots step along
    the angle, i.e. rotate around the axis at speed_deg_s."""
    return dict(stim, major_cm=DRUM_FIELD[0], minor_cm=DRUM_FIELD[1], speed_cm_s=stim.get('speed_deg_s', 0.0))


def drum_dot_dirs(stim, heading_deg, t, dots=None):
    """Unit view directions (n, 3) of the dots around the fish at time t."""
    D = rdk_dots(drum_rdk(stim), t) if dots is None else dots
    phi = np.radians(D[:, 0]); z = np.clip(D[:, 1] * np.pi / 180.0, -1.0, 1.0); c = np.sqrt(1.0 - z ** 2)
    e1, e2, a = drum_frame(stim, heading_deg)
    return (c * np.cos(phi))[:, None] * e1 + (c * np.sin(phi))[:, None] * e2 + z[:, None] * a


def drum_dot_mask(stim, V, heading_deg, t, dots=None):
    """Mask of view directions V (m, 3; from the fish's head) inside a dot: every dot is a disc of diameter_deg."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(V), bool)
    U = drum_dot_dirs(stim, heading_deg, t, dots)
    if len(U) == 0 or len(V) == 0:
        return out
    W = V / np.linalg.norm(V, axis=1, keepdims=True)
    rad = np.radians(stim.get('diameter_deg', 3.0) / 2.0)
    d, _ = cKDTree(U).query(W, k=1, distance_upper_bound=2 * np.sin(rad / 2))
    return np.isfinite(d)


def drum_dark(stim, V, heading_deg, t):
    """Dark-stripe mask for bars around the fish: period_deg (dark stripe = duty of it), speed_deg_s."""
    ph = (drum_angle_deg(stim, V, heading_deg) - stim.get('speed_deg_s', 0.0) * t) / stim.get('period_deg', 30.0)
    return np.mod(ph, 1.0) < stim.get('duty', 0.5)


# ---------------------------------------------------------------- simple motions (GUI): generate keyframes
MOTIONS = ('none', 'sweep', 'line')


def where_keys(stim):
    """The two path keys that say where a single object is, plus its angle key."""
    k = path_keys(stim)
    return k[0], k[1], k[2]


def apply_motion(stim, rig=None):
    """Rebuild stim['path'] from stim['motion'] (the GUI's shortcut for the keyframe table):
    none:  {p1, p2}                           still at (p1, p2)
    sweep: {p1, p2, p1_end, t0, dur}          p1 goes p1 -> p1_end from t0 over dur s (along the arc / around the wall)
    line:  {p1, p2, dir_deg, speed, t0, dur}  straight line at speed (cm/s) in direction dir_deg from t0 over dur s
    (p1, p2) = (azimuth deg, distance cm) fish frame; (x, y) cm arena; (around deg, height cm) bowl / cylinder;
    (along cm, height cm) screen. Direction: fish 0 = forward, 90 = right; arena ccw from +x; walls 0 = right,
    90 = up (seen from inside). orient_deg = the long axis: fish frame relative to the line to the fish
    (90 = along the arc), elsewhere the frame's angle_deg."""
    m = stim.get('motion')
    if not m or m.get('type') not in MOTIONS:
        return stim
    k1, k2, ka = where_keys(stim)
    fr = stim['frame']
    o = float(m.get('orient_deg', 90.0 if fr == 'fish' else 0.0))
    t0, dur = float(m.get('t0', 0.0)), max(float(m.get('dur', 1.0)), 1e-3)
    p1, p2 = float(m['p1']), float(m['p2'])

    def key(t, a, b, ang):
        return {'t': round(float(t), 6), k1: round(float(a), 6), k2: round(float(b), 6), ka: round(float(ang), 4)}
    if m['type'] == 'none':
        stim['path'] = [key(0.0, p1, p2, o)]
    elif m['type'] == 'sweep':
        stim['path'] = [key(t0, p1, p2, o), key(t0 + dur, float(m.get('p1_end', p1)), p2, o)]
    else:
        d, v = np.radians(float(m.get('dir_deg', 90.0))), float(m.get('speed', 1.0))
        if fr == 'fish':                       # straight line in the fish's frame: sample azimuth / distance densely
            x0, y0 = p2 * np.sin(np.radians(p1)), p2 * np.cos(np.radians(p1))     # x right, y forward
            T = np.linspace(0, dur, max(2, int(np.ceil(dur * 30)) + 1))
            X, Y = x0 + v * T * np.sin(d), y0 + v * T * np.cos(d)
            az = np.degrees(np.unwrap(np.arctan2(X, Y)))
            # the long axis stays fixed in the fish's frame, so its angle to the line to the fish changes
            stim['path'] = [key(t0 + t, a, np.hypot(x, y), o + (a - az[0])) for t, a, x, y in zip(T, az, X, Y)]
        elif fr == 'arena':
            stim['path'] = [key(t0, p1, p2, o), key(t0 + dur, p1 + v * dur * np.cos(d), p2 + v * dur * np.sin(d), o)]
        else:
            du, dh = v * dur * np.cos(d), v * dur * np.sin(d)       # along the surface (cm): right, up
            if fr == 'screen':
                stim['path'] = [key(t0, p1, p2, o), key(t0 + dur, p1 + du, p2 + dh, o)]
            else:                              # around (deg, ccw from above): right seen from inside = clockwise
                R = (rig or {}).get('cyl_inner_radius_cm', 2.0) if fr == 'cylinder' else \
                    (rig or {}).get('bowl_outer_diameter_cm', 5.9) / 2
                stim['path'] = [key(t0, p1, p2, o), key(t0 + dur, p1 - np.degrees(du / R), p2 + dh, o)]
    return stim


def motion_from_path(stim):
    """Motion record for a stimulus that has none: 'none' at its first keyframe if the path is one keyframe,
    'custom' (keyframe table) otherwise."""
    k1, k2, ka = where_keys(stim)
    k = stim['path'][0]
    return {'type': 'none' if len(stim['path']) == 1 else 'custom', 'p1': k[k1], 'p2': k[k2], 'orient_deg': k[ka],
            't0': k['t'], 'dur': 2.0, 'p1_end': k[k1], 'dir_deg': 90.0, 'speed': 1.0}


def view_distance_cm(sc, stim=None):
    """Eye-to-screen distance used to show sizes as visual angles: fish-locked objects at their distance;
    bottom rig: eye height (straight below); wall rigs: fish to wall."""
    rg, eye = sc['rig'], sc['fish']['eye']
    if stim is not None and stim['frame'] == 'fish' and stim['shape'] not in ('grating', 'rdk'):
        d = interp(stim, 0.0)['distance_cm']
        if stim.get('distance_to', 'edge') == 'edge':
            d += half_axes(stim)[1]
        return max(d, 1e-3)
    t, p = rg['type'], sc['fish']['pose']
    if t == 'bowl':
        return rg['bowl_outer_diameter_cm'] / 2 - rg['bowl_wall_cm']
    if t == 'cylinder':
        return max(rg['cyl_inner_radius_cm'] - np.hypot(p['x_cm'], p['y_cm']), 1e-3)
    if t == 'screen':
        a = np.radians(rg['screen_az_deg'])
        return max(rg['screen_distance_cm'] - (p['x_cm'] * np.cos(a) + p['y_cm'] * np.sin(a)), 1e-3)
    return max(eye['eye_height_cm'], 1e-3)


def visual_angle_deg(size_cm, dist_cm):
    return float(np.degrees(2 * np.arctan2(size_cm / 2.0, dist_cm)))


_RDK_CACHE = {}                 # stimulus parameters -> {update: (positions, ages)} checkpoints (+ the last state)
RDK_CHECKPOINT = 256


def rdk_lifetime_updates(stim):
    """Lifetime as a number of updates a dot stays visible (0 = no limit). lifetime_ms = how long a dot is visible
    before it is replotted at random; rounded to whole updates (at least 1). A scene may instead give 'lifetime' = the most
    consecutive steps, i.e. lifetime + 1 updates visible."""
    if 'lifetime_ms' not in stim and 'lifetime' in stim:
        L = int(stim['lifetime'])
        return 0 if L == 0 else L + 1
    ms = float(stim.get('lifetime_ms', 0))
    return 0 if ms <= 0 else max(1, int(round(ms / 1000.0 * stim['update_hz'])))


RDK_NOISE = {'direction': 'random direction', 'walk': 'random walk', 'replot': 'replotted every update'}


def _rdk_params(stim):
    n, W, H = int(stim['n_dots']), float(stim['major_cm']), float(stim['minor_cm'])
    return (n, W, H, float(stim['coherence']), rdk_lifetime_updates(stim), float(stim['speed_cm_s']) / stim['update_hz'],
            int(stim.get('seed', 1)), stim.get('noise', 'direction'))


def _rdk_start(prm):
    """State at update 0: random positions, ages spread evenly over the lifetime, exactly K signal dots, random
    noise directions."""
    n, W, H, c, N, step, seed, noise = prm
    rng = np.random.default_rng([seed, 0, 7])
    pos = rng.random((n, 2)) * [W, H]
    age = rng.permutation(np.arange(n) % N) if N > 0 else np.zeros(n, int)   # exactly even over the lifetime
    sig = np.zeros(n, bool)
    sig[rng.permutation(n)[:int(round(c * n))]] = True
    return pos, age, sig, rng.random(n) * 2 * np.pi


def _rdk_next(state, k, prm):
    """Update k (>= 1). Each dot keeps its role (signal or noise) for its whole life of N updates; then it reappears
    at a random place (age 0) with a role drawn so that exactly round(coherence x n) dots are signal dots, and a new
    noise direction. Living signal dots reappear one step further along l1; living noise dots one step in their own
    direction ('direction'), one step in a new random direction ('walk'), or at a random place ('replot')."""
    n, W, H, c, N, step, seed, noise = prm
    pos, age, sig, ndir = state
    rng = np.random.default_rng([seed, k, 11])
    age = age + 1
    dead = age >= N if N > 0 else np.zeros(n, bool)
    pos = pos.copy(); sig = sig.copy(); ndir = ndir.copy()
    live_sig, live_noise = sig & ~dead, ~sig & ~dead
    pos[live_sig, 0] += step
    if noise == 'replot':
        pos[live_noise] = rng.random((int(live_noise.sum()), 2)) * [W, H]
    else:
        th = ndir[live_noise] if noise == 'direction' else rng.random(int(live_noise.sum())) * 2 * np.pi
        pos[live_noise] += step * np.column_stack([np.cos(th), np.sin(th)])
    if dead.any():                                         # rebirth: keep exactly K signal dots
        idx = np.nonzero(dead)[0]
        need = int(round(c * n)) - int(live_sig.sum())
        new_sig = np.zeros(len(idx), bool)
        new_sig[rng.permutation(len(idx))[:max(need, 0)]] = True
        sig[idx] = new_sig
        pos[idx] = rng.random((len(idx), 2)) * [W, H]
        ndir[idx] = rng.random(len(idx)) * 2 * np.pi
        age[idx] = 0
    return np.mod(pos, [W, H]), age, sig, ndir


def rdk_state(stim, t):
    """(positions (n, 2) in the field's local frame, age, signal mask, noise direction) at time t; see rdk_dots."""
    prm = _rdk_params(stim)
    n, W, H = prm[:3]
    k = max(int(np.floor(t * stim['update_hz'] + 1e-9)), 0)
    cps = _RDK_CACHE.get(prm)
    if cps is None:
        if len(_RDK_CACHE) > 16:
            _RDK_CACHE.pop(next(iter(_RDK_CACHE)))
        cps = _RDK_CACHE[prm] = {0: _rdk_start(prm)}
    k0 = max(kk for kk in cps if kk <= k)
    state = cps[k0]
    for kk in range(k0 + 1, k + 1):
        state = _rdk_next(state, kk, prm)
        if kk % RDK_CHECKPOINT == 0:
            cps[kk] = state
    for kk in [kk for kk in cps if kk % RDK_CHECKPOINT]:   # keep one non-checkpoint state: the latest
        if kk != k:
            del cps[kk]
    cps[k] = state
    return (state[0] - np.array([W / 2, H / 2]),) + tuple(state[1:])


def rdk_dots(stim, t):
    """Dot positions (n, 2) of a random-dot kinematogram at time t, in the field's local frame (l1 along the motion
    direction, l2 across; field = [-W/2, W/2] x [-H/2, H/2], W = major_cm, H = minor_cm; positions wrap around).
    The dots are redrawn at update_hz and stay still in between, so all motion is apparent motion.
    Fixed roles with a limited lifetime: each dot is a signal or a noise dot for its whole life (lifetime_ms, N
    updates; 0 = no limit), then reappears at a random place with a new role. Exactly a fraction `coherence` of the
    dots are signal dots at every update; they step speed / update_hz along the motion direction. Noise dots
    (stim['noise']): 'direction' = the same step in their own random direction (default), 'walk' = the same step in
    a new random direction each update, 'replot' = a random place each update. The sequence is a fixed function of
    the seed, simulated from t = 0 with cached checkpoints, so any frame can be drawn on its own."""
    return rdk_state(stim, t)[0]


def motion_direction(stim, heading_deg=90.0):
    """Direction of motion of a grating / dot field as the user sees it, from the first keyframe:
    fish frame: deg clockwise from the fish's heading (0 forward, 90 right, -90 left, 180 back);
    arena frame: deg counter-clockwise from arena +x;
    cylinder / screen: deg as seen from the water side (0 right, 90 up, -90 down). The cylinder's surface angle_deg
    runs the other way round (0 = counter-clockwise seen from above = leftward seen from inside), so there
    direction = 180 - angle_deg;
    bowl: like the cylinder, for a fish at the centre facing the wall ahead of it (heading_deg = the fish's heading at
    the start): 0 = left to right across that wall, 90 = up that wall toward the rim. The pattern moves across the
    bottom of the bowl, toward arena direction (heading_deg - 90 + direction) ccw from +x."""
    k = stim['path'][0]
    if stim['frame'] == 'fish':
        return k['azimuth_deg'] - k['orientation_deg']
    if stim['frame'] == 'cylinder':
        return (180.0 - k['angle_deg'] + 180) % 360 - 180
    if stim['frame'] == 'bowl':
        return (bowl_world_direction(stim) - (heading_deg - 90.0) + 180) % 360 - 180
    return k['angle_deg']


def bowl_world_direction(stim):
    """Bowl pattern: direction of motion across the bottom, deg ccw from arena +x (the surface frame at the bottom
    is (rim direction at bowl_az + 90 deg, then toward bowl_az), so = bowl_az + 90 - angle_deg)."""
    k = stim['path'][0]
    return (k['bowl_az_deg'] + 90.0 - k['angle_deg'] + 180) % 360 - 180


def set_motion_direction(stim, d, heading_deg=90.0):
    """Set the direction of motion (see motion_direction) on every keyframe."""
    for k in stim['path']:
        if stim['frame'] == 'fish':
            k['orientation_deg'] = k['azimuth_deg'] - d
        elif stim['frame'] == 'cylinder':
            k['angle_deg'] = 180.0 - d
        elif stim['frame'] == 'bowl':
            k['angle_deg'] = k['bowl_az_deg'] + 90.0 - (d + heading_deg - 90.0)
        else:
            k['angle_deg'] = d


def direction_to_fish(stim, heading_deg):
    """A grating / dot-field direction as seen by the fish now (0 forward, 90 right): floor and bowl patterns through
    the fish's heading; walls: rightward on the wall = rightward for the fish (wall 0 = fish 90)."""
    if stim['frame'] == 'arena':
        return heading_deg - stim['path'][0]['angle_deg']
    if stim['frame'] == 'bowl':
        return heading_deg - bowl_world_direction(stim)
    if stim['frame'] in ('cylinder', 'screen'):
        return motion_direction(stim) + 90.0
    return motion_direction(stim)


def direction_from_fish(d_fish, frame, heading_deg):
    """The direction setting (see motion_direction, bowl relative to heading_deg) for a fish-seen direction."""
    if frame == 'arena':
        d = heading_deg - d_fish
    elif frame in ('cylinder', 'screen', 'bowl'):
        d = d_fish - 90.0 if frame != 'bowl' else 90.0 - d_fish
    else:
        d = d_fish
    return (d + 180.0) % 360.0 - 180.0


def rdk_mask(stim, t, l1, l2, dots=None):
    """Mask of local coordinates (l1, l2) covered by a dot (exact: k-d tree, periodic field)."""
    from scipy.spatial import cKDTree
    W, H, rad = stim['major_cm'], stim['minor_cm'], stim['diameter_cm'] / 2
    D = rdk_dots(stim, t) if dots is None else dots
    out = np.zeros(np.shape(l1), bool)
    inf = (np.abs(l1) <= W / 2) & (np.abs(l2) <= H / 2)
    if not inf.any() or len(D) == 0:
        return out
    tree = cKDTree(np.mod(D + [W / 2, H / 2], [W, H]), boxsize=[W, H])
    q = np.column_stack([np.mod(l1[inf] + W / 2, W), np.mod(l2[inf] + H / 2, H)])
    d, _ = tree.query(q, k=1, distance_upper_bound=rad)
    out[inf] = np.isfinite(d)
    return out


def rdk_mask_sphere(stim, P, Sp, dots=None, t=0.0):
    """Bowl: mask of surface points Sp (m, 3) covered by a dot, with every dot an exact disc of diameter_cm on the
    sphere (geodesic radius). Dot centres come from the field's flat local coordinates laid on the sphere around the
    field centre (azimuthal-equidistant, as bowl_local)."""
    from scipy.spatial import cKDTree
    W, H, rad, Ro = stim['major_cm'], stim['minor_cm'], stim['diameter_cm'] / 2, P['Ro']
    D = rdk_dots(stim, t) if dots is None else dots
    out = np.zeros(len(Sp), bool)
    if len(D) == 0 or len(Sp) == 0:
        return out
    rho = np.hypot(D[:, 0], D[:, 1])
    T = (D[:, :1] * P['e1'] + D[:, 1:] * P['e2']) / np.maximum(rho, 1e-12)[:, None]
    psi = rho / Ro
    U = np.cos(psi)[:, None] * P['C'] + np.sin(psi)[:, None] * T
    l1, l2 = bowl_local(P, Sp)
    inf = (np.abs(l1) <= W / 2) & (np.abs(l2) <= H / 2)
    if not inf.any():
        return out
    V = Sp[inf] / np.linalg.norm(Sp[inf], axis=1, keepdims=True)
    d, _ = cKDTree(U).query(V, k=1, distance_upper_bound=2 * np.sin(rad / (2 * Ro)))
    out[inf] = np.isfinite(d)
    return out


def half_axes(stim):
    if stim['shape'] == 'rdk':
        return stim['major_cm'] / 2, stim['minor_cm'] / 2
    if stim['shape'] == 'grating':
        return stim['period_cm'] / 2, stim['period_cm'] / 2
    if stim['shape'] == 'dot':
        return stim['diameter_cm'] / 2, stim['diameter_cm'] / 2
    if stim['shape'] == 'fish':
        return stim['body_length_cm'] / 2, fish_width(stim) / 2
    return stim['major_cm'] / 2, stim['minor_cm'] / 2


# top-view larva: half-width (fraction of body length) along the body, head (0) to tail (1)
FISH_S = [0, 0.02, 0.05, 0.10, 0.16, 0.25, 0.40, 0.60, 0.80, 0.95, 1.0]
FISH_W = [0, 0.045, 0.07, 0.085, 0.08, 0.06, 0.045, 0.032, 0.02, 0.012, 0.004]
_s = np.linspace(0, 1, 10001)
FISH_CENTROID = round(float(np.sum(_s * np.interp(_s, FISH_S, FISH_W)) / np.sum(np.interp(_s, FISH_S, FISH_W))), 3)  # 0.359


def fish_width(stim):
    return stim.get('body_width_cm', 2 * max(FISH_W) * stim['body_length_cm'])


def local_outline(stim, n=180):
    """Closed outline (n, 2) in the stimulus' local coordinates: x = long axis (fish: head toward +x), origin = path point."""
    if stim['shape'] == 'fish':
        L, f = stim['body_length_cm'], stim.get('anchor_frac', 0.0)
        sx = np.interp(np.linspace(0, 1, n // 2), np.linspace(0, 1, len(FISH_S)), FISH_S)
        w = np.interp(sx, FISH_S, FISH_W) * fish_width(stim) / (2 * max(FISH_W))   # half width, cm
        x = (f - sx) * L
        return np.column_stack([np.r_[x, x[::-1]], np.r_[w, -w[::-1]]])
    a, b = half_axes(stim)
    if stim['shape'] == 'bar':
        k = max(n // 4, 2)
        u = np.linspace(-1, 1, k, endpoint=False)
        return np.concatenate([np.column_stack([a * u, -b + 0 * u]), np.column_stack([a + 0 * u, b * u]),
                               np.column_stack([-a * u, b + 0 * u]), np.column_stack([-a + 0 * u, -b * u])])
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.cos(th), b * np.sin(th)])


def inside_local(stim, l1, l2):
    """Mask of local coordinates (l1 along the long axis) inside the stimulus."""
    if stim['shape'] == 'bar':
        a, b = half_axes(stim)
        return (np.abs(l1) <= a) & (np.abs(l2) <= b)
    if stim['shape'] != 'fish':
        a, b = half_axes(stim)
        return (l1 / a) ** 2 + (l2 / b) ** 2 <= 1
    from matplotlib.path import Path
    O = local_outline(stim, 200)
    R = np.max(np.hypot(O[:, 0], O[:, 1]))
    m = np.hypot(l1, l2) <= R
    out = np.zeros(np.shape(l1), bool)
    if m.any():
        out[m] = Path(O).contains_points(np.column_stack([l1[m], l2[m]]))
    return out


def outline(c, ang, a, b, n=180, stim=None):
    """Outline in the stimulus frame: ellipse with half axes a, b, or the stimulus' own shape if stim is given."""
    if stim is not None:
        O = local_outline(stim, n)
        lx, ly = O[:, 0], O[:, 1]
    else:
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        lx, ly = a * np.cos(th), b * np.sin(th)
    ca, sa = np.cos(ang), np.sin(ang)
    return np.column_stack([c[0] + ca * lx - sa * ly, c[1] + sa * lx + ca * ly])


def placement(stim, t):
    """Centre (in the stimulus' own frame), long-axis angle (rad, ccw from that frame's +x), half axes a >= b."""
    a, b = half_axes(stim)
    v = interp(stim, t)
    if stim['frame'] == 'arena':
        return np.array([v['x_cm'], v['y_cm']]), np.radians(v['angle_deg']), a, b
    az = np.radians(v['azimuth_deg'])
    u = np.array([np.sin(az), np.cos(az)])
    ang = np.arctan2(u[1], u[0]) + np.radians(v['orientation_deg'])
    d = v['distance_cm']
    if stim.get('distance_to', 'edge') == 'center':
        return d * u, ang, a, b
    lo, hi = 0.0, d + 2 * max(a, b) + 1
    for _ in range(50):                            # centre distance whose nearest edge is d from the origin
        m = (lo + hi) / 2
        if np.min(np.hypot(*outline(m * u, ang, a, b, 360, stim).T)) < d:
            lo = m
        else:
            hi = m
    return hi * u, ang, a, b


EYE_FRAC = 0.08          # midpoint between the eyes, fraction of the body length behind the snout


def fish_pose(sc, t):
    """(x, y, heading_deg) of the observer's eye midpoint at time t. Fixed pose: the pose is the eye midpoint.
    Trajectory (t, x_cm, y_cm, heading_deg): the tracked point sits track_point_frac of the body length behind the
    snout (default: centroid), so the eyes are (track_point_frac - EYE_FRAC) x body length ahead of it."""
    tr = sc['fish'].get('trajectory')
    if tr and tr.get('t'):
        T = np.asarray(tr['t'], float)
        h = np.degrees(np.unwrap(np.radians(np.asarray(tr['heading_deg'], float))))
        x, y, hd = float(np.interp(t, T, tr['x_cm'])), float(np.interp(t, T, tr['y_cm'])), float(np.interp(t, T, h))
        f = sc['fish']
        k = (f.get('track_point_frac', FISH_CENTROID) - EYE_FRAC) * f.get('body_length_cm', 0.5)
        return x + k * np.cos(np.radians(hd)), y + k * np.sin(np.radians(hd)), hd
    p = sc['fish']['pose']
    return p['x_cm'], p['y_cm'], p['heading_deg']


def load_trajectory_csv(path):
    """CSV with a header containing t, x_cm, y_cm, heading_deg (any column order)."""
    A = read_csv(path)
    need = ('t', 'x_cm', 'y_cm', 'heading_deg')
    miss = [k for k in need if k not in A.dtype.names]
    if miss:
        raise ValueError('trajectory CSV is missing columns: %s' % ', '.join(miss))
    A = drop_nan_rows(A, need)
    if not len(A):
        raise ValueError('trajectory CSV has no complete rows')
    A = A[np.argsort(A['t'], kind='stable')]
    return {k: A[k].tolist() for k in need}


def read_csv(path):
    """CSV with a header row -> numpy structured array (Excel's UTF-8 byte-order mark is skipped)."""
    return np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8-sig'))


def drop_nan_rows(A, cols):
    """Rows where any of cols is NaN (tracking gaps) are dropped: the fish is interpolated across the gap."""
    if not len(A):
        return A
    bad = np.zeros(len(A), bool)
    for c in cols:
        bad |= np.isnan(A[c])
    return A[~bad]


def placement_bowl(stim, t, Ro):
    """Bowl-surface stimulus: centre C (unit vector), tangent long / short axis directions e1, e2, half axes (cm)."""
    a, b = half_axes(stim)
    v = interp(stim, t)
    z = np.clip(-Ro + v['height_cm'], -Ro, Ro)
    r = np.sqrt(max(Ro ** 2 - z ** 2, 0.0))
    az = np.radians(v['bowl_az_deg'])
    C = np.array([r * np.cos(az), r * np.sin(az), z]) / Ro
    eh = np.array([-np.sin(az), np.cos(az), 0.0])            # horizontal, along the rim (ccw)
    ev = np.cross(C, eh)                                       # up the wall, toward the rim
    g = np.radians(v['angle_deg'])
    return {'C': C, 'e1': np.cos(g) * eh + np.sin(g) * ev, 'e2': -np.sin(g) * eh + np.cos(g) * ev, 'a': a, 'b': b, 'Ro': Ro}


def bowl_local(P, S):
    """Points S on the sphere -> geodesic (azimuthal-equidistant) coordinates (cm) around the stimulus centre."""
    U = S / np.linalg.norm(S, axis=-1, keepdims=True)
    p1, p2, c = U @ P['e1'], U @ P['e2'], U @ P['C']
    h = np.hypot(p1, p2)
    k = P['Ro'] * np.arctan2(h, c) / np.maximum(h, 1e-12)
    return k * p1, k * p2


def bowl_outline(P, stim, n=120):
    """3D outline of a bowl-surface stimulus (its local outline laid geodesically on the sphere)."""
    O = local_outline(stim, n)
    l1, l2 = O[:, 0], O[:, 1]
    L = np.hypot(l1, l2)
    T = (l1[:, None] * P['e1'] + l2[:, None] * P['e2']) / np.maximum(L, 1e-12)[:, None]
    psi = L / P['Ro']
    return P['Ro'] * (np.cos(psi)[:, None] * P['C'] + np.sin(psi)[:, None] * T)


def load_path_csv(stim, path):
    """Replace a stimulus' path with the rows of a CSV: t plus its frame's path keys (heading_deg = angle_deg)."""
    A = read_csv(path)
    cols = {('angle_deg' if c == 'heading_deg' else c): A[c] for c in A.dtype.names}
    need = ('t',) + tuple(path_keys(stim))
    miss = [k for k in need if k not in cols]
    if miss:
        raise ValueError('CSV is missing columns for a %s-frame stimulus: %s' % (stim['frame'], ', '.join(miss)))
    stim['path'] = [{k: float(cols[k][i]) for k in need} for i in range(len(cols['t']))]
    return stim


def read_fish_csv(path):
    """Fish trajectories CSV -> {fish id: dict(t, x_cm, y_cm, heading_deg)}. Without a fish column: one fish, id 1."""
    A = read_csv(path)
    need = ('t', 'x_cm', 'y_cm', 'heading_deg')
    miss = [k for k in need if k not in A.dtype.names]
    if miss:
        raise ValueError('fish CSV is missing columns: %s' % ', '.join(miss))
    if 'fish' in A.dtype.names and len(A) and np.isnan(A['fish']).any():
        raise ValueError('fish CSV: the fish column must hold numbers (1, 2, 3, ...)')
    A = drop_nan_rows(A, need)
    ids = A['fish'] if 'fish' in A.dtype.names else np.ones(len(A))
    out = {}
    for i in np.unique(ids):
        B = A[ids == i]
        B = B[np.argsort(B['t'])]
        out[int(i) if float(i).is_integer() else float(i)] = {k: B[k].tolist() for k in need}
    return out


def import_fish_csv(sc, path, observer=None, **kw):
    """CSV fish trajectories -> observer + fish stimuli (see import_fish_tracks)."""
    return import_fish_tracks(sc, read_fish_csv(path), observer, **kw)


def import_fish_tracks(sc, F, observer=None, body_length_cm=0.6, body_width_cm=0.1, color=0.0, anchor_frac=None):
    """{id: dict(t, x_cm, y_cm, heading_deg)} -> the observing fish (id `observer`, or keep the current one with None)
    plus one arena-frame fish stimulus per other fish. Extends the scene duration to the end of the trajectories."""
    for i, tr in F.items():
        if i == observer:
            sc['fish'].update(trajectory=tr, body_length_cm=body_length_cm, body_width_cm=body_width_cm,
                              track_point_frac=FISH_CENTROID if anchor_frac is None else anchor_frac)
            continue
        st = new_stimulus('fish', frame='arena', name='fish %s' % i, duration=sc['duration_s'])
        st.update(on=[], body_length_cm=body_length_cm, body_width_cm=body_width_cm, color=color,
                  anchor_frac=FISH_CENTROID if anchor_frac is None else anchor_frac,
                  path=[{'t': t, 'x_cm': x, 'y_cm': y, 'angle_deg': h} for t, x, y, h in
                        zip(tr['t'], tr['x_cm'], tr['y_cm'], tr['heading_deg'])])
        sc['stimuli'].append(st)
    sc['duration_s'] = max(sc['duration_s'], max(max(tr['t']) for tr in F.values()))
    return F


# ---------------------------------------------------------------- MATLAB tracking files
HEADING_CONVENTIONS = {'north_cw': 'from north (+y), clockwise (compass)',
                       'north_ccw': 'from north (+y), counter-clockwise',
                       'east_ccw': 'from east (+x), counter-clockwise (maths)'}


def load_mat(path):
    """All variables of a .mat file (v7.3 / HDF5 included) as numpy arrays (MATLAB orientation kept)."""
    try:
        import scipy.io as sio
        d = sio.loadmat(path)
        return {k: v for k, v in d.items() if not k.startswith('__')}
    except (NotImplementedError, ValueError):                     # -v7.3 files are HDF5
        import h5py
        out = {}
        with h5py.File(path, 'r') as f:
            for k, v in f.items():
                if isinstance(v, h5py.Dataset) and v.dtype.kind in 'fiub':
                    out[k] = np.array(v).T                        # h5py reads MATLAB arrays transposed
        return out


def mat_matrices(path):
    """{name: shape} of the numeric 2D (or n x 1) variables: candidates for x, y, heading."""
    return {k: v.shape for k, v in load_mat(path).items()
            if isinstance(v, np.ndarray) and v.dtype.kind in 'fiub' and v.ndim == 2 and max(v.shape) > 1}


FPS_NAMES = ('fps', 'FPS', 'frame_rate', 'framerate')


def mat_fps(path):
    """Frame rate stored in the file (a scalar variable named fps / FPS / frame_rate), or None."""
    d = load_mat(path)
    for n in FPS_NAMES:
        if n in d and np.size(d[n]) == 1:
            return float(np.ravel(d[n])[0])
    return None


def guess_vars(names):
    """Best guesses for the x, y and heading variable names."""
    low = {n.lower(): n for n in names}

    def pick(*cands):
        for c in cands:
            for l, n in low.items():
                if l == c:
                    return n
        for c in cands:
            for l, n in low.items():
                if l.startswith(c):
                    return n
        return None
    return pick('x', 'xpos', 'pos_x'), pick('y', 'ypos', 'pos_y'), pick('heading', 'ori', 'theta', 'angle', 'head', 'h')


def heading_units(h):
    """'rad' if every value fits in +-2 pi, else 'deg'. Call it on all fish of a file at once: one fish that only
    turns a few degrees would otherwise look like radians."""
    h = np.asarray(h, float)
    return 'rad' if np.any(np.isfinite(h)) and np.nanmax(np.abs(h)) <= 2 * np.pi + 0.01 else 'deg'


def to_app_heading(h, convention, units='auto'):
    """Heading array -> degrees counter-clockwise from +x (the app's convention)."""
    h = np.asarray(h, float)
    if units == 'auto':
        units = heading_units(h)
    if units == 'rad':
        h = np.degrees(h)
    if convention == 'north_cw':
        return 90.0 - h
    if convention == 'north_ccw':
        return 90.0 + h
    return h


def read_fish_mat(path, xvar, yvar, hvar, fps=None, convention='north_cw', units='auto', fish_in_rows=True, t0=0.0):
    """n fish x t samples matrices (x, y in cm from the arena centre, heading) -> {fish 1..n: dict(t, x_cm, y_cm,
    heading_deg)}. fps None = the file's fps variable. Samples where any value is NaN are dropped (the fish is
    interpolated across the gap)."""
    if fps is None:
        fps = mat_fps(path)
        if not fps:
            raise ValueError('no frame rate given and no fps variable in %s' % path)
    d = load_mat(path)
    X, Y, H = (np.atleast_2d(np.asarray(d[v], float)) for v in (xvar, yvar, hvar))
    if not fish_in_rows:
        X, Y, H = X.T, Y.T, H.T
    if not (X.shape == Y.shape == H.shape):
        raise ValueError('x, y and heading have different shapes: %s %s %s' % (X.shape, Y.shape, H.shape))
    if not fps > 0:
        raise ValueError('frame rate must be positive, got %s' % fps)
    if units == 'auto':                                # one decision for the whole file, not per fish
        units = heading_units(H)
    T = t0 + np.arange(X.shape[1]) / float(fps)
    out = {}
    for i in range(X.shape[0]):
        ok = ~(np.isnan(X[i]) | np.isnan(Y[i]) | np.isnan(H[i]))
        if ok.sum() < 2:
            continue
        h = to_app_heading(H[i][ok], convention, units)
        out[i + 1] = {'t': T[ok].tolist(), 'x_cm': X[i][ok].tolist(), 'y_cm': Y[i][ok].tolist(),
                      'heading_deg': np.degrees(np.unwrap(np.radians(h))).tolist()}
    return out
