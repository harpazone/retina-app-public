"""Stimulus log: what a rig script actually drew, frame by frame, in one CSV file.

Writing (in the rig script; standard library only, so this file can be copied next to any experiment.py):

    from stimlog import StimLog
    log = StimLog('trial000_stimlog.csv', rig='bottom', arena_diameter_cm=9.5, units='arena_radius',
                  angle_convention='east_ccw', observer_point='eyes', observer_body_length_cm=0.55)
    ...every frame:
    log.observer(t, fish_x, fish_y, fish_heading)                    # the tracked fish (optional)
    log.stim(t, 'left', 'ellipse', x, y, angle, major, minor, visible=shown)
    log.stim(t, 'neighbour 3', 'dot', x, y, 0, diameter)
    ...
    log.close()                                                      # or use `with StimLog(...) as log:`

File: '#' comment lines (the first holds the settings as JSON), then CSV rows
    t, id, shape, x, y, angle_deg, major, minor, color, visible
id 'observer' = the fish that watches; any other id = one stimulus. Shapes: ellipse, dot (major = diameter),
bar (major = length, minor = width), fish (top-view silhouette: major = body length, minor = body width).
x, y: position of the stimulus centre (fish: the point given by fish_point) on the bottom screen, arena centre at 0.
All lengths (positions and sizes) are in `units`: 'cm' or 'arena_radius' (multiplied by arena_diameter_cm / 2).
Angles (stimulus long axis, fish heading) follow `angle_convention`: 'east_ccw' (counter-clockwise from +x, the
app's own convention) or 'north_cw' (clockwise from +y, compass). Degrees.
visible: 1 drawn, 0 not drawn (e.g. hidden during a bout, or between stimuli). color: 0 black ... 1 white.
Log a row whenever a stimulus is drawn or changes; a stimulus that is not drawn can be logged with visible = 0
(position ignored) or simply not logged.

Reading: load_stimlog(path) -> scene (scene.py) with the observer's trajectory and one arena-frame stimulus per id.
"""
import csv, json, math

FIELDS = ('t', 'id', 'shape', 'x', 'y', 'angle_deg', 'major', 'minor', 'color', 'visible')
MAGIC = 'retina_app stimulus log'
SHAPES = ('ellipse', 'dot', 'bar', 'fish')


class StimLog:
    def __init__(self, path, rig='bottom', arena_diameter_cm=9.5, units='cm', angle_convention='east_ccw',
                 observer_point='eyes', observer_body_length_cm=0.5, background=1.0, fish_point=0.359, **extra):
        """observer_point: where the logged observer x, y sits: 'eyes' (head-tracking rigs) or 'centroid', or a
        fraction of the body length behind the snout. fish_point: the same for fish-shaped stimuli (default:
        silhouette centroid). extra: anything else worth keeping (experiment, fish, trial, ...)."""
        assert units in ('cm', 'arena_radius') and angle_convention in ('east_ccw', 'north_cw')
        self.f = open(path, 'w', newline='', encoding='utf-8')
        meta = dict(format=MAGIC, version=1, rig=rig, arena_diameter_cm=arena_diameter_cm, units=units,
                    angle_convention=angle_convention, observer_point=observer_point,
                    observer_body_length_cm=observer_body_length_cm, background=background, fish_point=fish_point)
        meta.update(extra)
        self.f.write('# ' + json.dumps(meta) + '\n')
        self.w = csv.writer(self.f)
        self.w.writerow(FIELDS)
        self.n = 0

    def _row(self, r):
        self.w.writerow(r)
        self.n += 1
        if self.n % 2000 == 0:
            self.f.flush()                     # a crash loses at most a few seconds

    def observer(self, t, x, y, heading):
        self._row(('%.5f' % t, 'observer', 'fish', '%.6g' % x, '%.6g' % y, '%.4f' % heading, '', '', '', 1))

    def stim(self, t, sid, shape, x, y, angle_deg, major, minor=None, color=0.0, visible=True):
        assert shape in SHAPES, shape
        assert str(sid) != 'observer'
        self._row(('%.5f' % t, sid, shape, '%.6g' % x, '%.6g' % y, '%.4f' % angle_deg, '%.6g' % major,
                   '' if minor is None else '%.6g' % minor, '%.3g' % color, int(bool(visible))))

    def close(self):
        if not self.f.closed:
            self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def read_stimlog(path):
    """-> (settings dict, {id: list of row dicts sorted by t}) with numbers converted, nothing rescaled."""
    meta, rows = {}, {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        lines = []
        for ln in f:
            if ln.startswith('#'):
                s = ln[1:].strip()
                if s.startswith('{') and not meta:
                    meta = json.loads(s)
            elif ln.strip():
                lines.append(ln)
    if meta.get('format') != MAGIC:
        raise ValueError('%s is not a retina_app stimulus log (first comment line must hold its settings)' % path)
    for r in csv.DictReader(lines):
        num = lambda k, d=float('nan'): float(r[k]) if r.get(k, '') not in ('', None) else d
        rows.setdefault(r['id'], []).append(dict(t=num('t'), shape=r['shape'], x=num('x'), y=num('y'),
                                                 angle=num('angle_deg'), major=num('major'), minor=num('minor'),
                                                 color=num('color', 0.0), visible=int(num('visible', 1))))
    for v in rows.values():
        v.sort(key=lambda r: r['t'])
    return meta, rows


def _intervals(rows, t0):
    """Runs of visible samples -> [[start, end], ...]. A run ends at the next sample that is not visible, or one
    sample step after its last sample when the stimulus stops being logged (a gap > 3 sample steps)."""
    ts = [r['t'] for r in rows]
    d = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
    dt = d[len(d) // 2] if d else 0.0
    out, start, prev = [], None, None
    for r in rows:
        if start is not None and (not r['visible'] or r['t'] - prev > 3 * dt):
            out.append([start - t0, (r['t'] if not r['visible'] else prev + dt) - t0]); start = None
        if r['visible'] and start is None:
            start = r['t']
        prev = r['t']
    if start is not None:
        out.append([start - t0, prev + dt - t0])
    return out


def _thin(path, keys, tol=1e-9):
    """Drop keyframes equal to both neighbours (static stretches); interpolation gives the same result."""
    if len(path) < 3:
        return path
    keep = [path[0]]
    for a, b, c in zip(path, path[1:], path[2:]):
        if any(abs(b[k] - a[k]) > tol or abs(c[k] - b[k]) > tol for k in keys):
            keep.append(b)
    keep.append(path[-1])
    return keep


def load_stimlog(path, fps=30):
    """Stimulus log -> scene. Time 0 = the first logged row. Sizes are taken as constant per stimulus (median)."""
    from . import scene as S
    meta, rows = read_stimlog(path)
    if meta.get('rig', 'bottom') != 'bottom':
        raise ValueError('stimulus logs are read for the bottom rig only (this one: %s)' % meta['rig'])
    k = meta['arena_diameter_cm'] / 2 if meta.get('units') == 'arena_radius' else 1.0
    ang = (lambda a: 90.0 - a) if meta.get('angle_convention') == 'north_cw' else (lambda a: a)
    t0 = min(r[0]['t'] for r in rows.values())
    t1 = max(r[-1]['t'] for r in rows.values())
    sc = S.default_scene()
    sc['name'] = meta.get('name') or path.replace('\\', '/').split('/')[-1].rsplit('.', 1)[0]
    sc['duration_s'], sc['fps'] = round(t1 - t0, 4), fps
    sc['rig'].update(type='bottom', arena_diameter_cm=meta['arena_diameter_cm'], background=meta.get('background', 1.0))
    notes = []
    obs = [r for r in rows.pop('observer', []) if not math.isnan(r['x'])]
    if obs:
        op = meta.get('observer_point', 'eyes')
        frac = S.EYE_FRAC if op == 'eyes' else S.FISH_CENTROID if op == 'centroid' else float(op)
        sc['fish'].update(trajectory={'t': [r['t'] - t0 for r in obs], 'x_cm': [r['x'] * k for r in obs],
                                      'y_cm': [r['y'] * k for r in obs], 'heading_deg': [ang(r['angle']) for r in obs]},
                          body_length_cm=meta.get('observer_body_length_cm', 0.5), track_point_frac=frac)
    else:
        notes.append('no observer rows: the fish sits at the arena centre facing +y (edit its pose)')
    for sid, R in rows.items():
        shape = R[0]['shape']
        st = S.new_stimulus(shape, frame='arena', name=str(sid), duration=sc['duration_s'])
        V = [r for r in R if r['visible'] and not math.isnan(r['x'])] or R
        med = lambda key: sorted(r[key] for r in V)[len(V) // 2]
        maj, mnr = med('major') * k, med('minor') * k
        if any(abs(r['major'] * k - maj) > 0.01 * maj for r in V):
            notes.append('%s: size changes during the log; using the median (%.3g cm)' % (sid, maj))
        if shape == 'dot':
            st['diameter_cm'] = maj
        elif shape == 'fish':
            st.update(body_length_cm=maj, anchor_frac=meta.get('fish_point', S.FISH_CENTROID))
            if not math.isnan(mnr):
                st['body_width_cm'] = mnr
        else:
            st['major_cm'] = maj
            st['minor_cm'] = maj if math.isnan(mnr) else mnr
        st['color'] = V[0]['color']
        st['distance_to'] = 'center'
        P = [{'t': r['t'] - t0, 'x_cm': r['x'] * k, 'y_cm': r['y'] * k, 'angle_deg': ang(r['angle'])}
             for r in R if r['visible'] and not math.isnan(r['x'])]
        st['path'] = _thin(P, ('x_cm', 'y_cm', 'angle_deg')) or [{'t': 0.0, 'x_cm': 0.0, 'y_cm': 0.0, 'angle_deg': 0.0}]
        st['on'] = _intervals(R, t0) or [[0.0, 0.0]]
        sc['stimuli'].append(st)
    sc['log_notes'] = notes
    return sc
