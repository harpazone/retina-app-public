"""Rendering: retina images of both eyes for a scene at time t, the figure layout, and MP4 / PDF export."""
import copy, warnings
import numpy as np
import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Wedge
import matplotlib.patheffects as pe
from .eyes import EyeGrid, EYE_KEYS, eye_frame
from .rigs import make_rig, SURFACE_FRAMES
from . import scene as S
from .video import movie_path

NO_SCREEN = np.array([0.80, 0.84, 0.90])          # rays that miss the screen (above the horizon, beyond the arena)
EYE_COL = {'L': '#3b6fb6', 'R': '#d2691e'}


def drum_centre(sc, rig):
    """Bars around the fish: (head = midpoint between the eyes in the bowl frame, heading deg), at the start."""
    p0 = S.fish_pose(sc, 0.0)
    E = [rig.eye_world(side, p0, sc['fish']['eye'])[0] for side in 'LR']
    return (E[0] + E[1]) / 2, p0[2]


class Renderer:
    def __init__(self, ss=2, dish_pieces=24):
        self.ss, self._key, self.grid = ss, None, None
        self.dish_pieces = dish_pieces                # dish rig: capsules per fish body (fewer = faster, coarser)
        self._tkey, self._traced = None, {}           # ray-trace cache: the last pose / rig / eye (static fish -> traced once)

    def _grid(self, sc):
        eye = sc['fish']['eye']
        key = (tuple(eye[k] for k in EYE_KEYS), sc['view']['pixels'], self.ss)
        if key != self._key:
            self.grid, self._key = EyeGrid(eye, sc['view']['pixels'] * self.ss), key
        return self.grid

    def render(self, sc, t):
        """-> dict(L=img, R=img, disc=mask, area={(stim name, eye): um^2}, skipped=[names]). img: n x n, NaN = no screen."""
        g = self._grid(sc)
        rig = make_rig(sc['rig'])
        eye = sc['fish']['eye']
        pose = S.fish_pose(sc, t)
        placed, skipped = [], []
        for st in sc['stimuli']:
            if not S.frame_ok(sc, st):
                skipped.append(st['name'])
            elif S.is_on(st, t):
                placed.append((st, rig.place(st, t) if st['frame'] in SURFACE_FRAMES else S.placement(st, t)))
        out = {'area': {}, 'pose': pose, 'placed': placed, 'skipped': skipped, 'rig': rig, 't': t}
        if sc['rig']['type'] == 'dish':
            return self._render_dish(sc, out, g)
        dots = {}                                          # dot positions, shared by both eyes
        drum_c = None
        if sc['rig']['type'] == 'bowl' and any(S.is_drum(st) for st, P in placed):
            drum_c = drum_centre(sc, rig)                  # bars around the fish: the head at the start
        tkey = (self._key, tuple(np.round(pose, 9)), repr(sorted(sc['rig'].items())))
        if tkey != self._tkey:
            self._tkey, self._traced = tkey, {}
        for side in 'LR':
            if side not in self._traced:
                self._traced[side] = (rig.trace(g, side, pose, eye), {})
            H, index = self._traced[side]                  # index: per-frame strip indices, cached with the trace
            ok = H['ok']
            img = np.where(ok, float(sc['rig']['background']), np.nan)
            for st, P in placed:
                if st['shape'] == 'rdk' and S.is_drum(st) and st['frame'] == 'bowl':   # dots around the fish
                    if st['name'] not in dots:
                        dots[st['name']] = S.rdk_dots(S.drum_rdk(st), t)
                    m = ok.copy()
                    m[ok] = S.drum_dot_mask(st, H['bowl'][ok] - drum_c[0], drum_c[1], t, dots[st['name']])
                    img[m] = float(st['color'])
                    out['area'][(st['name'], side)] = float(np.sum(g.domega[m]) * g.eye_radius_um ** 2)
                    continue
                if st['shape'] == 'rdk':                           # random-dot kinematogram in its field
                    if st['frame'] in SURFACE_FRAMES:
                        l1, l2 = rig.local(P, H[st['frame']])
                    else:
                        c, ang = P[0], P[1]
                        px, py = H[st['frame']]
                        dx, dy = px - c[0], py - c[1]
                        l1, l2 = np.cos(ang) * dx + np.sin(ang) * dy, -np.sin(ang) * dx + np.cos(ang) * dy
                    if st['name'] not in dots:
                        dots[st['name']] = S.rdk_dots(st, t)
                    m = ok.copy()
                    with np.errstate(invalid='ignore'):
                        if st['frame'] == 'bowl':                  # exact discs on the sphere
                            m[ok] = S.rdk_mask_sphere(st, P, H['bowl'][ok], dots[st['name']])
                        else:
                            m[ok] = S.rdk_mask(st, t, l1[ok], l2[ok], dots[st['name']])
                    img[m] = float(st['color'])
                    out['area'][(st['name'], side)] = float(np.sum(g.domega[m]) * g.eye_radius_um ** 2)
                    continue
                if S.is_drum(st) and st['frame'] == 'bowl':       # bars around the fish (fixed angular width)
                    m = ok.copy()
                    m[ok] = S.drum_dark(st, H['bowl'][ok] - drum_c[0], drum_c[1], t)
                    img[m] = float(st['color'])
                    continue
                if st['shape'] == 'grating':                       # square-wave stripes over the whole screen
                    if st['frame'] in SURFACE_FRAMES:
                        l1, _ = rig.local(P, H[st['frame']])
                    else:
                        c, ang = P[0], P[1]
                        px, py = H[st['frame']]
                        l1 = np.cos(ang) * (px - c[0]) + np.sin(ang) * (py - c[1])
                    with np.errstate(invalid='ignore'):
                        m = ok & (S.grating_dark(st, l1, t))
                    img[m] = float(st['color'])
                    continue
                if st['frame'] in SURFACE_FRAMES:
                    l1, l2 = rig.local(P, H[st['frame']])
                    m = ok.copy()
                    m[ok] = S.inside_local(st, l1[ok], l2[ok])
                else:
                    c, ang, a, b = P
                    if st['frame'] not in index:
                        index[st['frame']] = _StripIndex(*H[st['frame']], ok)
                    rr = (st.get('body_length_cm', 0) if st['shape'] == 'fish' else np.hypot(a, b)) * 1.01
                    cand = index[st['frame']].near(c, rr)            # pixels whose screen point is near the stimulus
                    px, py = H[st['frame']]
                    dx, dy = px.ravel()[cand] - c[0], py.ravel()[cand] - c[1]
                    ca, sa = np.cos(ang), np.sin(ang)
                    m = np.zeros(ok.shape, bool)
                    m.ravel()[cand[S.inside_local(st, ca * dx + sa * dy, -sa * dx + ca * dy)]] = True
                img[m] = float(st['color'])
                out['area'][(st['name'], side)] = float(np.sum(g.domega[m]) * g.eye_radius_um ** 2)
            out[side] = _downsample(img, self.ss)
        n = sc['view']['pixels']
        u = (np.arange(n) + 0.5) / n * 2 - 1
        out['disc'] = np.hypot(*np.meshgrid(u, u)) <= 1
        return out

    def _render_dish(self, sc, out, g):
        """Real fish in a dish: neighbours as 3D bodies at swimming depth, surface reflections, Snell window
        (arena3d.render_eyes_fast)."""
        from . import arena3d as A3
        dish = out['rig']
        keep = [(st, P) for st, P in out['placed'] if st['shape'] == 'fish']
        out['skipped'] += [st['name'] for st, P in out['placed'] if st['shape'] != 'fish']
        out['placed'] = keep
        bodies, names = dish_bodies(sc, dish, keep, self.dish_pieces)
        x, y, hd = out['pose']
        L = sc['fish'].get('body_length_cm', 0.5)
        z = dish.body_z(x, y, 0.12 * L)
        fr = A3.render_eyes_fast(dish, g, sc['fish']['eye'], (x, y), np.radians(hd), z, bodies)
        for side in 'LR':
            out[side] = _downsample(fr[side], self.ss)
        out['area'] = {(names[k], side): v for (k, side), v in fr['area'].items()}
        n = sc['view']['pixels']
        u = (np.arange(n) + 0.5) / n * 2 - 1
        out['disc'] = np.hypot(*np.meshgrid(u, u)) <= 1
        return out


def dish_bodies(sc, dish, placed, nseg=24):
    """Fish stimuli -> 3D bodies (arena3d) along their straight midlines; other shapes are not part of a real dish."""
    from . import arena3d as A3
    bodies, names = [], []
    for st, P in placed:
        if st['shape'] != 'fish':
            continue
        c, ang = P[0], P[1]
        L, f = st['body_length_cm'], st.get('anchor_frac', 0.0)
        s = np.linspace(0, 1, 12)
        x = (f - s) * L                                         # snout (+x) to tail, origin = path point
        mid = np.column_stack([c[0] + np.cos(ang) * x, c[1] + np.sin(ang) * x])
        sm = (s[:-1] + s[1:]) / 2
        wid = np.interp(sm, S.FISH_S, S.FISH_W) * S.fish_width(st) / max(S.FISH_W)
        cc = mid.mean(0)
        bodies.append(A3.body_ellipsoids(mid, wid, dish.body_z(cc[0], cc[1], 0.12 * L), L, nseg=nseg))
        names.append(st['name'])
    return bodies, names


class _StripIndex:
    """Screen points of the pixels that see the screen, sorted into vertical strips, so that each stimulus is only
    tested against the pixels whose screen point lies within its bounding box (exact: a pixel belongs to a stimulus
    when its sample point is inside it)."""

    def __init__(self, X, Y, ok, w=0.05):
        self.idx = np.flatnonzero(ok)
        x, self.y = X.ravel()[self.idx], Y.ravel()[self.idx]
        self.w = w
        k = np.floor(x / w).astype(np.int64)
        o = np.argsort(k, kind='stable')
        self.idx, self.y, self.k = self.idx[o], self.y[o], k[o]

    def near(self, c, r):
        lo = np.searchsorted(self.k, int(np.floor((c[0] - r) / self.w)), 'left')
        hi = np.searchsorted(self.k, int(np.floor((c[0] + r) / self.w)), 'right')
        sel = np.abs(self.y[lo:hi] - c[1]) <= r
        return self.idx[lo:hi][sel]


def _downsample(img, k):
    if k == 1:
        return img
    n = img.shape[0] // k
    B = img[:n * k, :n * k].reshape(n, k, n, k)
    good = np.sum(~np.isnan(B), axis=(1, 3))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m = np.nanmean(B, axis=(1, 3))
    return np.where(good * 2 >= k * k, m, np.nan)


def to_rgba(img, disc):
    rgba = np.zeros(img.shape + (4,))
    v = np.clip(np.nan_to_num(img, nan=0.0), 0, 1)
    rgba[..., :3] = v[..., None]
    nan = np.isnan(img)
    rgba[nan, :3] = NO_SCREEN
    rgba[..., 3] = disc.astype(float)
    return rgba


def _clear(a):
    """Remove what was drawn on an axes but keep its set-up (much faster than Axes.clear, which rebuilds the axis
    and tick objects: ~3x faster drawing while playing)."""
    for art in list(a.images) + list(a.collections) + list(a.lines) + list(a.patches) + list(a.texts) + list(a.artists):
        art.remove()
    a.set_title('')


class FrameFigure:
    """Two retina discs + a top view (fish frame, heading up)."""

    TOP_FULL, TOP_HALF, WALL = [0.70, 0.12, 0.28, 0.75], [0.70, 0.50, 0.28, 0.34], [0.71, 0.10, 0.27, 0.30]
    # with a camera video: four columns (discs narrower, top / wall view in the third, camera in the fourth)
    LAYOUT = {False: dict(L=[0.02, 0.12, 0.30, 0.75], R=[0.34, 0.12, 0.30, 0.75]),
              True: dict(L=[0.025, 0.12, 0.215, 0.70], R=[0.285, 0.12, 0.215, 0.70], vid=[0.78, 0.12, 0.21, 0.70],
                         top_full=[0.535, 0.12, 0.215, 0.70], top_half=[0.535, 0.50, 0.215, 0.32], wall=[0.55, 0.10, 0.20, 0.28])}

    def __init__(self, fig=None, dpi=160, font_scale=1.0):
        self.fs = font_scale                       # >1 for the on-screen GUI view, 1 for exported figures
        matplotlib.rcParams.update({'font.size': 7 * font_scale, 'axes.linewidth': 0.6})
        self.fig = fig or Figure(figsize=(8, 3.2), dpi=dpi)
        f = self.fig
        self.ax = {'L': f.add_axes([0.02, 0.12, 0.30, 0.75]), 'R': f.add_axes([0.34, 0.12, 0.30, 0.75]),
                   'top': f.add_axes(self.TOP_FULL), 'wall': f.add_axes(self.WALL), 'vid': f.add_axes([0.78, 0.12, 0.21, 0.75])}
        self.ax['wall'].set_visible(False); self.ax['vid'].set_visible(False)
        self.title = f.text(0.5, 0.96, '', ha='center', va='top', fontsize=8 * self.fs)

    def draw(self, sc, fr, t, selected=None):
        """selected: name of a stimulus to highlight in the top / wall views (the GUI's current stimulus)."""
        self.sel = selected
        inv = sc['view']['retina_orientation']
        sep = '\n' if len(sc.get('name', '')) > 40 else '    '          # long names: two title lines
        self.title.set_text('%s%st = %.2f s    %s' % (sc.get('name', ''), sep, t,
                            'retina of each eye (image inverted by the lens)' if inv else 'visual field of each eye (not inverted)'))
        half = sc['fish']['eye']['eye_field_deg'] / 2
        for side in 'LR':
            a = self.ax[side]
            _clear(a)
            rgba = to_rgba(fr[side], fr['disc'])
            if inv:
                rgba = rgba[::-1, ::-1]
            a.imshow(rgba, extent=[-1, 1, -1, 1], interpolation='none')
            for ang in (30, 60):
                if ang < half:
                    a.add_patch(Circle((0, 0), ang / half, fill=False, lw=0.3, ec='#999', ls=':'))
            a.plot([-1, 1], [0, 0], color='#999', lw=0.4, ls='--')
            a.add_patch(Circle((0, 0), 1, fill=False, lw=1.0, ec=EYE_COL[side]))
            # retina view: lens-inverted, labelled by retina part (light from below -> dorsal retina);
            # field view: labelled by visual-field direction. In both, the nasal side faces the middle.
            part = 'retina' if inv else 'field'
            lab = ('temporal ' + part, 'nasal ' + part) if side == 'L' else ('nasal ' + part, 'temporal ' + part)
            up, down = 'dorsal ' + part, 'ventral ' + part
            a.text(-1.04, 0, lab[0], ha='right', va='center', rotation=90, fontsize=6 * self.fs)
            a.text(1.04, 0, lab[1], ha='left', va='center', rotation=270, fontsize=6 * self.fs)
            a.text(0, 1.05, up, ha='center', va='bottom', fontsize=6 * self.fs)
            a.text(0, -1.05, down, ha='center', va='top', fontsize=6 * self.fs)
            a.text(-1.0, 1.0, 'left eye' if side == 'L' else 'right eye', color=EYE_COL[side], fontsize=7 * self.fs, va='top')
            ar = ['%s %.0f um2' % (n, v) for (n, s), v in fr['area'].items() if s == side and v > 0]
            a.text(0, -1.22, '\n'.join(ar[:4]), ha='center', va='top', fontsize=5.5 * self.fs)
            a.set_xlim(-1.15, 1.15); a.set_ylim(-1.15, 1.15); a.set_aspect('equal'); a.axis('off')
        self._top(sc, fr)
        wall = sc['rig']['type'] in ('cylinder', 'screen')
        fixed = getattr(self, 'fixed_layout', False)           # set fixed_layout = True to place the axes yourself
        vid = bool(movie_path(sc) and sc['video'].get('panel', False)) and not fixed
        if not fixed:
            lay = self.LAYOUT[vid]
            self.ax['L'].set_position(lay['L']); self.ax['R'].set_position(lay['R'])
            if vid:
                self.ax['top'].set_position(lay['top_half'] if wall else lay['top_full'])
                self.ax['wall'].set_position(lay['wall'])
            else:
                self.ax['top'].set_position(self.TOP_HALF if wall else self.TOP_FULL)
                self.ax['wall'].set_position(self.WALL)
            self.ax['vid'].set_visible(vid)
        self.ax['wall'].set_visible(wall)
        if wall:
            self._wall(sc, fr)
        a = self.ax['vid']
        if vid:
            _clear(a)
            c = fr.get('video')
            hwc = sc['video'].get('crop_halfwidth_cm', 1.0)
            if c is not None:
                a.imshow(c, cmap='gray', extent=[-hwc, hwc, -hwc, hwc], interpolation='bilinear')
            else:
                a.text(0, 0, 'no movie frame\nat this time', ha='center', va='center', fontsize=6 * self.fs)
            a.set_xlim(-hwc, hwc); a.set_ylim(-hwc, hwc); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
            a.set_title('camera (head up)', fontsize=7 * self.fs)

    def _top(self, sc, fr):
        a = self.ax['top']
        _clear(a)
        if sc['rig']['type'] == 'bowl':
            return self._bowl_map(a, sc, fr)
        hw = sc['view']['topview_halfwidth_cm']
        eye = sc['fish']['eye']
        pose = fr['pose']
        bg = float(sc['rig']['background'])
        a.set_facecolor(NO_SCREEN)
        x0, y0, hd = pose
        r = np.radians(-(hd - 90.0))

        def to_fish(X, Y):                                              # arena / bowl frame -> fish frame
            dx, dy = np.asarray(X) - x0, np.asarray(Y) - y0
            return np.cos(r) * dx - np.sin(r) * dy, np.sin(r) * dx + np.cos(r) * dy
        rt = sc['rig']['type']
        if rt == 'cylinder':
            rig = fr['rig']
            a.add_patch(Circle(to_fish(0, 0), rig.Ro, color=(bg, bg, bg), lw=0, zorder=0))
            a.add_patch(Circle(to_fish(0, 0), rig.Ri, color='white', ec='#888', lw=0.4, zorder=0))
        elif rt == 'screen':
            rig = fr['rig']
            a.set_facecolor('white')
            ends = [rig.do * rig.n + k * rig.W / 2 * rig.u for k in (-1, 1)]
            P1, P2 = [np.array(to_fish(e[0], e[1])) for e in ends]
            a.plot([P1[0], P2[0]], [P1[1], P2[1]], color='#999', lw=2.5, zorder=0, solid_capstyle='butt')
        elif rt == 'bowl':
            rig = fr['rig']
            a.add_patch(Circle(to_fish(0, 0), rig.Ro, color=(bg, bg, bg), lw=0, zorder=0))
            a.add_patch(Circle(to_fish(0, 0), rig.Ri, fill=False, ec='#888', lw=0.4, zorder=0))
            for hcm in (1.0, 2.0):                                      # height rings on the outer surface
                zz = -rig.Ro + hcm
                a.add_patch(Circle(to_fish(0, 0), np.sqrt(rig.Ro ** 2 - zz ** 2), fill=False, ec='#bbb', lw=0.3, ls=':', zorder=0))
        elif rt == 'dish':                                              # real dish: floor edge solid, water edge dashed
            dish = fr['rig']
            fl = float(dish.p['floor'])
            a.set_facecolor((0.55, 0.55, 0.55))
            a.add_patch(Circle(to_fish(0, 0), dish.p['water_radius_cm'], color=(fl, fl, fl), lw=0, zorder=0))
            a.add_patch(Circle(to_fish(0, 0), dish.Rf, fill=False, ec='#444', lw=0.5, zorder=0))
            a.add_patch(Circle(to_fish(0, 0), dish.p['water_radius_cm'], fill=False, ec='#444', lw=0.5, ls='--', zorder=0))
        else:
            a.add_patch(Circle(to_fish(0, 0), sc['rig']['arena_diameter_cm'] / 2, color=(bg, bg, bg), lw=0, zorder=0))
        for side in 'LR':
            E, ax_, _, _ = eye_frame(side, eye)
            th = np.degrees(np.arctan2(ax_[1], ax_[0]))
            h = eye['eye_field_deg'] / 2
            a.add_patch(Wedge(E[:2], 3 * hw, th - h, th + h, color=EYE_COL[side], alpha=0.07, lw=0, zorder=1))
            a.plot([E[0], E[0] + 3 * hw * ax_[0]], [E[1], E[1] + 3 * hw * ax_[1]], color=EYE_COL[side], lw=0.8, ls='--',
                   zorder=2)                                            # eye axis = centre of the disc
        for st, P in fr['placed']:
            col = float(st['color'])
            if st['shape'] == 'rdk':
                if st['frame'] in ('arena', 'fish'):                # the dots on the floor screen, one artist
                    from matplotlib.collections import EllipseCollection
                    from .rigs import fish_to_arena
                    D = S.rdk_dots(st, fr['t'])
                    c, ang = P[0], P[1]
                    X = c[0] + np.cos(ang) * D[:, 0] - np.sin(ang) * D[:, 1]
                    Y = c[1] + np.sin(ang) * D[:, 0] + np.cos(ang) * D[:, 1]
                    if st['frame'] == 'arena':
                        X, Y = to_fish(X, Y)
                    Xa, Ya = fish_to_arena(pose, X, Y)
                    keep = np.hypot(Xa, Ya) <= sc['rig']['arena_diameter_cm'] / 2
                    dd = st['diameter_cm']
                    a.add_collection(EllipseCollection(dd, dd, 0, units='xy', offsets=np.column_stack([X[keep], Y[keep]]),
                                                       transOffset=a.transData, facecolors=[(col, col, col)], zorder=0.6))
                continue
            if st['shape'] == 'grating':
                if st['frame'] in ('arena', 'fish'):                # stripes on the floor screen, in the fish frame
                    u = np.linspace(-hw, hw, 240)
                    X, Y = np.meshgrid(u, u)
                    from .rigs import fish_to_arena
                    Xa, Ya = fish_to_arena(pose, X, Y)
                    c, ang = P[0], P[1]
                    Xs, Ys = (Xa, Ya) if st['frame'] == 'arena' else (X, Y)
                    l1 = np.cos(ang) * (Xs - c[0]) + np.sin(ang) * (Ys - c[1])
                    dark = S.grating_dark(st, l1, fr['t']) & (np.hypot(Xa, Ya) <= sc['rig']['arena_diameter_cm'] / 2)
                    rgba = np.zeros(X.shape + (4,)); rgba[..., :3] = col; rgba[..., 3] = dark * 0.85
                    a.imshow(rgba, extent=[-hw, hw, -hw, hw], origin='lower', interpolation='nearest', zorder=0.5)
                continue
            sel = st['name'] == getattr(self, 'sel', None)
            if st['frame'] in SURFACE_FRAMES:              # on a wall the outline is edge-on from above: draw it thick
                O = fr['rig'].outline3d(P, st)
                a.add_patch(Polygon(np.column_stack(to_fish(O[:, 0], O[:, 1])), closed=True, color=(col, col, col),
                                    ec='#f1c40f' if sel else '#c0392b', lw=3.5 if sel else 2.5, zorder=3))
                continue
            c, ang, aa, bb = P
            O = S.outline(c, ang, aa, bb, 120, st)
            if st['frame'] == 'arena':
                O = np.column_stack(to_fish(O[:, 0], O[:, 1]))
            a.add_patch(Polygon(O, closed=True, color=(col, col, col), ec='#f1c40f' if sel else '#c0392b',
                                lw=1.6 if sel else 0.4, zorder=3))
        arrows = [(st, P) for st, P in fr['placed'] if st['shape'] in ('grating', 'rdk') and st['frame'] in ('arena', 'fish')]
        for j, (st, P) in enumerate(arrows):                            # direction of motion, top-left corner
            ang = P[1] + (r if st['frame'] == 'arena' else 0.0)         # arena angle -> fish frame (heading up)
            x0a, y0a, ln = -hw * 0.72, hw * (0.72 - 0.3 * j), hw * 0.22
            ar = a.annotate('', xy=(x0a + ln * np.cos(ang), y0a + ln * np.sin(ang)), xytext=(x0a, y0a),
                            arrowprops=dict(arrowstyle='-|>,head_width=0.4,head_length=0.6', color='#c0392b', lw=2), zorder=7)
            ar.arrow_patch.set_path_effects([pe.Stroke(linewidth=4, foreground='w'), pe.Normal()])
            a.text(x0a, y0a - hw * 0.14, st['name'], ha='center', va='top', fontsize=5 * self.fs, color='#c0392b', zorder=7)
        sb = 0.5 if hw < 2 else 1.0
        fb = sc['fish']                                                 # observer silhouette, eye midpoint at the origin
        O = S.local_outline({'shape': 'fish', 'body_length_cm': fb.get('body_length_cm', 0.5),
                             'body_width_cm': fb.get('body_width_cm', 0.085), 'anchor_frac': S.EYE_FRAC}, 120)
        crop = fr.get('video')
        if crop is not None and sc['video'].get('overlay', True):       # the fish's own body from the camera
            from .video import body_overlay
            hwc = sc['video'].get('crop_halfwidth_cm', 1.0)
            a.imshow(body_overlay(crop), extent=[-hwc, hwc, -hwc, hwc], interpolation='bilinear', zorder=4)
        else:
            a.add_patch(Polygon(np.column_stack([-O[:, 1], O[:, 0]]), closed=True, color='#666', alpha=0.6, lw=0, zorder=4))
        for side in 'LR':
            E = eye_frame(side, eye)[0]
            a.add_patch(Circle(E[:2], 0.025, color=EYE_COL[side], zorder=5))
        a.plot([hw * 0.45, hw * 0.45 + sb], [-hw * 0.9] * 2, color='k', lw=1, zorder=6)
        a.text(hw * 0.45 + sb / 2, -hw * 0.86, '%g mm' % (10 * sb), ha='center', va='bottom', fontsize=6 * self.fs)
        a.set_xlim(-hw, hw); a.set_ylim(-hw, hw); a.set_aspect('equal')
        a.set_xticks([]); a.set_yticks([])
        a.set_title('top view (heading up)' if (sc.get('video') or {}).get('panel') else 'top view (fish frame, heading up)', fontsize=7 * self.fs)
        if fr['skipped']:
            a.text(0, hw * 0.92, 'not shown on this rig: ' + ', '.join(fr['skipped']), ha='center', va='top', fontsize=5 * self.fs, color='#c0392b')

    def _bowl_map(self, a, sc, fr):
        """The bowl seen from above and flattened: distance from the centre of the panel = distance from the bottom of
        the bowl along its surface (rim at the edge), direction = direction around the bowl, fish heading up. Shows
        what is drawn on the bowl (as the cylinder / screen panels do), the fish and its eye axes."""
        rig, t = fr['rig'], fr['t']
        x0, y0, hd = fr['pose']
        Ro, eye = rig.Ro, sc['fish']['eye']
        rmax = Ro * np.pi / 2
        n = 241 if self.fs > 1 else 401
        u = np.linspace(-rmax, rmax, n)
        X, Y = np.meshgrid(u, u)
        r = np.hypot(X, Y)
        inb = r <= rmax
        h = np.radians(hd)
        fwd, right = np.array([np.cos(h), np.sin(h)]), np.array([np.sin(h), -np.cos(h)])
        dirn = (X[..., None] * right + Y[..., None] * fwd) / np.maximum(r, 1e-12)[..., None]
        psi = r / Ro
        G = np.concatenate([Ro * np.sin(psi)[..., None] * dirn, -Ro * np.cos(psi)[..., None]], -1)
        img = np.full(X.shape, float(sc['rig']['background']))
        for st, P in fr['placed']:
            if st['frame'] != 'bowl':
                continue
            m = np.zeros(X.shape, bool)
            if S.is_drum(st):
                C = drum_centre(sc, rig)
                m[inb] = (S.drum_dark(st, G[inb] - C[0], C[1], t) if st['shape'] == 'grating' else
                          S.drum_dot_mask(st, G[inb] - C[0], C[1], t))
            elif st['shape'] == 'rdk':
                m[inb] = S.rdk_mask_sphere(st, P, G[inb], None, t)
            else:
                l1, l2 = rig.local(P, G[inb])
                m[inb] = S.grating_dark(st, l1, t) if st['shape'] == 'grating' else S.inside_local(st, l1, l2)
            img[m] = float(st['color'])
        rgba = np.dstack([img, img, img, inb.astype(float)])
        a.set_facecolor('w')
        a.imshow(np.clip(rgba, 0, 1), extent=[-rmax, rmax, -rmax, rmax], origin='lower', interpolation='nearest')
        a.add_patch(Circle((0, 0), rmax, fill=False, ec='#555', lw=0.8))
        pats = [st for st, P in fr['placed'] if st['frame'] == 'bowl' and st['shape'] in ('grating', 'rdk')
                and not S.is_drum(st)]
        for j, st in enumerate(pats):                           # direction of motion across the bottom
            w = np.radians(S.bowl_world_direction(st))
            v = np.array([np.cos(w), np.sin(w)])
            vx, vy = v @ right, v @ fwd
            ox, oy = -0.75 * rmax, (0.8 - 0.3 * j) * rmax
            ar = a.annotate('', xy=(ox + 0.25 * rmax * vx, oy + 0.25 * rmax * vy), xytext=(ox, oy), zorder=7,
                            arrowprops=dict(arrowstyle='-|>,head_width=0.4,head_length=0.6', color='#c0392b', lw=2))
            ar.arrow_patch.set_path_effects([pe.Stroke(linewidth=4.5, foreground='w'), pe.Normal()])
        rr = np.hypot(x0, y0)                                   # the fish, above the bowl point straight below it
        pf = Ro * np.arcsin(min(rr / rig.Ri, 1.0)) / max(rr, 1e-12) * np.array([x0, y0])
        fx, fy = pf @ right, pf @ fwd
        for side in 'LR':
            _, ax_, _, _ = eye_frame(side, eye)
            ln, = a.plot([fx, fx + 2 * rmax * ax_[0]], [fy, fy + 2 * rmax * ax_[1]], color=EYE_COL[side], lw=0.8, ls='--')
            ln.set_clip_path(Circle((0, 0), rmax, transform=a.transData))
        a.annotate('', xy=(fx, fy + 0.12 * rmax), xytext=(fx, fy - 0.05 * rmax), zorder=6,
                   arrowprops=dict(arrowstyle='-|>,head_width=0.35,head_length=0.6', color='#c0392b', lw=1.5))
        a.set_xlim(-rmax * 1.03, rmax * 1.03); a.set_ylim(-rmax * 1.03, rmax * 1.03); a.set_aspect('equal')
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title('bowl from above, flattened (heading up)', fontsize=7 * self.fs)
        a.text(0, -rmax * 1.08, 'edge = rim, %.1f cm from the bottom along the bowl' % rmax, ha='center', va='top',
               fontsize=5.5 * self.fs)

    def _wall(self, sc, fr):
        """The wall (cylinder, unrolled) or flat screen face-on, as seen from the fish's side, with what is drawn on it."""
        a = self.ax['wall']
        _clear(a)
        rig, rt, t = fr['rig'], sc['rig']['type'], fr['t']
        x0, y0, hd = fr['pose']
        bg = float(sc['rig']['background'])
        zs = np.linspace(0, rig.H, 160)
        if rt == 'cylinder':                       # x = azimuth around the cylinder from the fish's heading, right +
            xs = np.linspace(-180, 180, 481)
            az = np.radians(hd - xs)
            X, Z = np.meshgrid(az, zs)
            G = np.stack([rig.Ro * np.cos(X), rig.Ro * np.sin(X), Z], -1)
        else:                                      # x = position along the screen, right as seen from the water
            xs = np.linspace(-rig.W / 2, rig.W / 2, 481)
            X, Z = np.meshgrid(xs, zs)
            G = rig.do * rig.n + X[..., None] * rig.u + Z[..., None] * np.array([0, 0, 1.0])
        img = np.full(X.shape, bg)
        for st, P in fr['placed']:
            if st['frame'] != rt:
                continue
            l1, l2 = rig.local(P, G)
            if st['shape'] == 'grating':
                m = S.grating_dark(st, l1, t)
            elif st['shape'] == 'rdk':
                m = S.rdk_mask(st, t, l1, l2)
            else:
                m = S.inside_local(st, l1, l2)
            img[m] = float(st['color'])
        a.imshow(img, extent=[xs[0], xs[-1], 0, rig.H], origin='lower', cmap='gray', vmin=0, vmax=1,
                 aspect='auto', interpolation='nearest')
        if self.sel is not None:                   # outline of the selected stimulus
            for st, P in fr['placed']:
                if st['frame'] == rt and st['name'] == self.sel and st['shape'] not in ('grating', 'rdk'):
                    O = rig.outline3d(P, st)
                    if rt == 'cylinder':
                        u = np.unwrap(np.radians(hd) - np.arctan2(O[:, 1], O[:, 0]))
                        u = np.degrees(u - 2 * np.pi * np.round(np.mean(u) / (2 * np.pi)))
                    else:
                        u = O @ rig.u
                    a.add_patch(Polygon(np.column_stack([u, O[:, 2]]), closed=True, fill=False, ec='#f1c40f', lw=1.2))
        for j, (st, P) in enumerate([(st, P) for st, P in fr['placed'] if st['frame'] == rt and st['shape'] in ('grating', 'rdk')]):
            g = P['g']                                                  # surface angle (cylinder: 0 = ccw from above)
            cx_ = -np.cos(g) if rt == 'cylinder' else np.cos(g)         # panel x: right as seen from inside / the water
            x0a, y0a = 0.12, 0.82 - 0.25 * j                            # axes fraction (the panel is not to scale)
            ar = a.annotate('', xy=(x0a + 0.1 * cx_, y0a + 0.15 * np.sin(g)), xytext=(x0a, y0a), xycoords='axes fraction',
                            textcoords='axes fraction', zorder=7,
                            arrowprops=dict(arrowstyle='-|>,head_width=0.4,head_length=0.6', color='#c0392b', lw=2))
            ar.arrow_patch.set_path_effects([pe.Stroke(linewidth=4.5, foreground='w'), pe.Normal()])
        eye = sc['fish']['eye']
        a.axhline(eye['eye_height_cm'], color='#999', lw=0.6, ls='--')
        p = np.array([x0, y0])
        fwd, right = np.array([np.cos(np.radians(hd)), np.sin(np.radians(hd))]), np.array([np.sin(np.radians(hd)), -np.cos(np.radians(hd))])

        def hit(d):                                # where a horizontal ray from the fish meets the wall -> x coordinate
            if rt == 'cylinder':
                b = p @ d
                tt = -b + np.sqrt(max(b * b - (p @ p - rig.Ri ** 2), 0))
                q = p + tt * d
                return (hd - np.degrees(np.arctan2(q[1], q[0])) + 180) % 360 - 180
            dn = d @ rig.n[:2]
            if dn <= 1e-9:
                return None
            q = p + (rig.d - p @ rig.n[:2]) / dn * d
            return q @ rig.u[:2]
        for side in 'LR':
            _, ax_, _, _ = eye_frame(side, eye)                         # fish frame: x right, y forward
            v = hit(ax_[0] * right + ax_[1] * fwd)
            if v is not None:
                a.axvline(v, color=EYE_COL[side], lw=0.8, ls='--')
        v = hit(fwd)
        if v is not None:
            a.plot([v], [eye['eye_height_cm']], marker='v', color='k', ms=4 * self.fs, ls='none')
        a.set_xlim(xs[0], xs[-1]); a.set_ylim(0, rig.H)
        if rt == 'cylinder':
            a.set_xticks([-180, -90, 0, 90, 180]); a.set_xticklabels(['back', 'L 90', 'front', 'R 90', 'back'])
            a.set_title('wall, unrolled (from inside)', fontsize=7 * self.fs)
        else:
            a.set_xlabel('along the screen (cm)', fontsize=6 * self.fs)
            a.set_title('screen, seen from the fish', fontsize=7 * self.fs)
        a.set_ylabel('height (cm)', fontsize=6 * self.fs)
        a.tick_params(labelsize=5.5 * self.fs, length=2)


def frame_times(sc):
    return np.arange(0, sc['duration_s'] + 1e-9, 1.0 / sc['fps'])


_EXP = {}


def _exp_init(sc):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    _EXP['sc'], _EXP['R'], _EXP['F'] = sc, Renderer(), FrameFigure(dpi=240)
    _EXP['C'] = FigureCanvasAgg(_EXP['F'].fig)


def _exp_frame(job):
    t, crop = job if isinstance(job, tuple) else (job, None)
    fr = _EXP['R'].render(_EXP['sc'], t)
    fr['video'] = crop
    _EXP['F'].draw(_EXP['sc'], fr, t)
    _EXP['C'].draw()
    return np.asarray(_EXP['C'].buffer_rgba())[..., :3].copy()


def export_mp4(sc, path, progress=None, workers=None):
    """Render the whole scene to an MP4 (1920 x 768). workers: parallel processes (default: all cores but 2; 1 = in
    this process). progress(i, n) is called after each frame; returning False cancels."""
    import imageio, os
    sc = hires(sc)
    sc['view']['pixels'] = min(sc['view']['pixels'], 601)     # each disc is ~580 px wide in a 1920 x 768 frame
    T = frame_times(sc)
    workers = max(1, (os.cpu_count() or 2) - 2) if workers is None else max(1, int(workers))
    workers = min(workers, len(T))
    w = imageio.get_writer(path, fps=sc['fps'], codec='libx264', quality=8, macro_block_size=16)
    src, pool = None, None
    if movie_path(sc):                                      # camera crops: read here in order (fast sequential reads)
        from .video import VideoSource, crop
        src = VideoSource(sc['video']['path'])
        jobs = ((t, crop(sc, t, S.fish_pose(sc, t), src)) for t in T)
    else:
        jobs = (t for t in T)
    try:
        if workers == 1:
            _exp_init(sc)
            frames = (_exp_frame(j) for j in jobs)
            pool = None
        else:
            import multiprocessing as mp
            old = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
            for k in old:
                os.environ[k] = '1'                               # one numpy thread per worker: they share the cores
            try:
                pool = mp.get_context('spawn').Pool(workers, initializer=_exp_init, initargs=(sc,))
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            frames = pool.imap(_exp_frame, jobs, chunksize=2)
        for i, img in enumerate(frames):
            w.append_data(img)
            if progress and not progress(i + 1, len(T)):
                break
    finally:
        if workers > 1 and pool is not None:
            pool.terminate()
        if src is not None:
            src.close()
        w.close()


def hires(sc):
    """Copy of the scene rendered at the export resolution (view.export_pixels, default 801 = ~0.2 deg / pixel)."""
    sc = copy.deepcopy(sc)
    sc['view']['pixels'] = max(sc['view']['pixels'], int(sc['view'].get('export_pixels', 801)) | 1)
    return sc


def export_pdf(sc, t, path):
    sc = hires(sc)
    F = FrameFigure()
    fr = Renderer().render(sc, t)
    if movie_path(sc):
        from .video import VideoSource, crop
        src = VideoSource(sc['video']['path'])
        fr['video'] = crop(sc, t, fr['pose'], src)
        src.close()
    F.draw(sc, fr, t)
    F.fig.savefig(path)
