"""Real fish in a dish: what each eye of a free-swimming fish sees (not a projection rig).

World frame (cm): dish centre on the floor at the origin, +z up, x / y = the camera's top view (y up in the image).
Dish: flat floor of radius Rf, wall = quarter circle of radius wall_r rising from the floor's edge (tangent to the
floor) to vertical at the rim. Water depth D; the water edge (radius water_radius_cm, what the tracking sees) is
where the wall reaches z = D:  Rf = water_radius - sqrt(wall_r^2 - (wall_r - D)^2).
The water body (floor, wall, surface) is convex, so a ray from a point in the water leaves it exactly once.

What a ray from the eye meets, nearest first:
  * a fish body: chain of ellipsoids along the fish's midline (width from the tracked blob, height from a side-view
    profile), value `fish`;
  * the floor / wall (matte, sandblasted): value `floor`;
  * the surface: within the critical angle (48.6 deg from vertical) the ray leaves the water: `sky` (dark walls and
    cameras above), brightening to `sky_rim` toward the edge of the window (indirect room light at low elevation);
    beyond it, total internal reflection: the ray is mirrored and traced again (fish, floor / wall).
All fish swim at depth fish_z_cm (body centre), raised where the wall makes the water shallow.
"""
import numpy as np

DISH = dict(water_radius_cm=6.3, water_depth_cm=0.8, wall_radius_cm=1.0, fish_z_cm=0.6,
            floor=0.7, fish=0.15, sky=0.08, sky_rim=0.45, rim_width_deg=12.0, n_water=1.333, reflections=True)

# side view of a larva: height of the opaque (pigmented) body / body length, snout (0) to tail (1). The median fin
# fold and caudal fin are nearly transparent, so they are left out: the body tapers to a slim caudal peduncle.
# Approximate proportions of a ~8 mm larva.
HEIGHT_S = [0.0, 0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]
HEIGHT_H = [0.03, 0.08, 0.11, 0.12, 0.11, 0.08, 0.05, 0.03, 0.015]


class Dish:
    def __init__(self, **kw):
        self.p = dict(DISH, **kw)
        p = self.p
        self.D, self.w = p['water_depth_cm'], p['wall_radius_cm']
        self.Rf = p['water_radius_cm'] - np.sqrt(self.w ** 2 - (self.w - self.D) ** 2)
        self.crit = np.degrees(np.arcsin(1.0 / p['n_water']))

    def bottom_z(self, r):
        """Height of the floor / wall at radius r (inf outside the dish)."""
        r = np.asarray(r, float)
        u = np.clip(r - self.Rf, 0, None)
        z = self.w - np.sqrt(np.clip(self.w ** 2 - u ** 2, 0, None))
        return np.where(r <= self.Rf, 0.0, np.where(u < self.w, z, np.inf))

    def body_z(self, x, y, height):
        """Body-centre height of a fish at (x, y): fish_z, raised over the curved wall, kept under the surface."""
        zb = self.bottom_z(np.hypot(x, y))
        return float(np.clip(max(self.p['fish_z_cm'], zb + height / 2 + 0.01), 0, self.D - height / 2 - 0.01))

    def exit(self, O, Dr):
        """Distance to where rays leave the water, and whether they leave through the surface."""
        dz = Dr[:, 2]
        M = len(O)
        t = np.full(M, np.inf)
        surf = np.zeros(M, bool)
        dn, up = dz < -1e-9, dz > 1e-9
        tf = np.where(dn, -O[:, 2] / np.where(dn, dz, -1), np.inf)              # floor plane
        Pf = O + np.where(np.isfinite(tf), tf, 0)[:, None] * Dr
        on_floor = dn & (np.hypot(Pf[:, 0], Pf[:, 1]) <= self.Rf)
        t[on_floor] = tf[on_floor]
        ts = np.where(up, (self.D - O[:, 2]) / np.where(up, dz, 1), np.inf)     # surface plane
        Ps = O + np.where(np.isfinite(ts), ts, 0)[:, None] * Dr
        on_surf = up & (np.hypot(Ps[:, 0], Ps[:, 1]) <= self.p['water_radius_cm'])
        t[on_surf] = ts[on_surf]; surf[on_surf] = True
        w = np.nonzero(~on_floor & ~on_surf)[0]                               # the rest leave through the wall
        if len(w):
            o, d = O[w], Dr[w]
            hi = np.minimum(np.minimum(tf[w], ts[w]), 40.0)
            lo = np.zeros(len(w))
            for _ in range(36):
                m = (lo + hi) / 2
                P = o + m[:, None] * d
                b = P[:, 2] < self.bottom_z(np.hypot(P[:, 0], P[:, 1]))
                hi = np.where(b, m, hi); lo = np.where(b, lo, m)
            t[w] = hi
        return t, surf

    def sky_value(self, Dr):
        th = np.degrees(np.arccos(np.clip(Dr[:, 2], -1, 1)))               # angle from straight up
        x = np.clip((th - (self.crit - self.p['rim_width_deg'])) / self.p['rim_width_deg'], 0, 1)
        return self.p['sky'] + (self.p['sky_rim'] - self.p['sky']) * x * x * (3 - 2 * x)


def body_ellipsoids(mid, width, z, length=None, nseg=24):
    """Midline (k+1, 2) cm snout -> tail, widths (k,) cm, body-centre height z -> one fish body: a chain of
    elliptic capsules (tube of elliptical cross-section, width x height, with rounded joints) along the midline.
    Neighbouring capsules share their end cross-sections, so the surface is smooth (no beads)."""
    sl0 = np.hypot(*np.diff(mid, axis=0).T)
    s0 = np.r_[0, np.cumsum(sl0)]
    L = length or s0[-1]
    sm = (s0[:-1] + s0[1:]) / 2
    s1 = np.linspace(0, s0[-1], nseg + 1)
    w = np.interp((s1[:-1] + s1[1:]) / 2, sm, width)
    h = np.interp((s1[:-1] + s1[1:]) / s0[-1] / 2, HEIGHT_S, HEIGHT_H) * L
    wr, hr = np.maximum(w, 0.01) / 2, np.maximum(h, 0.01) / 2
    s1 = s1.copy()
    s1[0] += wr[0]; s1[-1] -= wr[-1]                                       # rounded ends stay inside the outline
    P = np.stack([np.interp(s1, s0, mid[:, 0]), np.interp(s1, s0, mid[:, 1])], 1)
    seg = np.diff(P, axis=0)
    ln = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-6)
    u = np.c_[seg / ln[:, None], np.zeros(nseg)]
    n = np.c_[-u[:, 1], u[:, 0], np.zeros(nseg)]
    c = np.c_[(P[:-1] + P[1:]) / 2, np.full(nseg, z)]
    return dict(c=c, u=u, n=n, e=ln / 2 / wr, wr=wr, hr=hr, rad=np.max(np.linalg.norm(c - c.mean(0), axis=1)) + ln.max() + max(wr.max(), hr.max()))


def _capsules(o, d, B):
    """First hit distance of rays (m, 3) with one body's capsules (inf = none)."""
    zz = np.array([0, 0, 1.0])
    best = np.full(len(o), np.inf)
    for j in range(len(B['c'])):
        v = o - B['c'][j]
        ox, oy, oz = v @ B['u'][j] / B['wr'][j], v @ B['n'][j] / B['wr'][j], v @ zz / B['hr'][j]
        dx, dy, dz = d @ B['u'][j] / B['wr'][j], d @ B['n'][j] / B['wr'][j], d @ zz / B['hr'][j]
        e = B['e'][j]
        a = dy * dy + dz * dz; b = oy * dy + oz * dz; cc = oy * oy + oz * oz - 1
        disc = b * b - a * cc
        with np.errstate(invalid='ignore', divide='ignore'):
            t = (-b - np.sqrt(disc)) / a
        t = np.where((disc >= 0) & (a > 1e-12) & (t > 1e-6) & (np.abs(ox + t * dx) <= e), t, np.inf)
        A2 = dx * dx + dy * dy + dz * dz
        for sx in (-e, e):                                                  # rounded ends: unit spheres
            qx = ox - sx
            b2 = qx * dx + oy * dy + oz * dz; c2 = qx * qx + oy * oy + oz * oz - 1
            disc2 = b2 * b2 - A2 * c2
            with np.errstate(invalid='ignore'):
                t2 = (-b2 - np.sqrt(disc2)) / A2
            t = np.minimum(t, np.where((disc2 >= 0) & (t2 > 1e-6), t2, np.inf))
        best = np.minimum(best, t)
    return best


def hit_bodies(O, Dr, bodies):
    """Nearest positive hit distance of rays (M, 3) with the fish bodies -> t (inf = none), fish index (-1)."""
    M = len(O)
    tbest, who = np.full(M, np.inf), np.full(M, -1)
    for k, B in enumerate(bodies):
        cen = B['c'].mean(0)
        V = cen - O
        tc = np.sum(V * Dr, 1)
        cand = (tc > -B['rad']) & (np.sum(V * V, 1) - tc ** 2 <= B['rad'] ** 2)   # ray passes the bounding sphere
        if not cand.any():
            continue
        idx = np.nonzero(cand)[0]
        tk = _capsules(O[idx], Dr[idx], B)
        better = tk < tbest[idx]
        tbest[idx[better]] = tk[better]; who[idx[better]] = k
    return tbest, who


def trace(dish, O, Dr, bodies):
    """Value seen along each ray, the fish hit directly (-1 none) and the fish seen in the surface mirror (-1 none)."""
    p = dish.p
    tf, who = hit_bodies(O, Dr, bodies)
    te, surf = dish.exit(O, Dr)
    val = np.full(len(O), p['floor'])
    fish = tf < te
    val[fish] = p['fish']
    mirror_who = np.full(len(O), -1)
    s = surf & ~fish
    if s.any():
        win = np.degrees(np.arccos(np.clip(Dr[s, 2], -1, 1))) < dish.crit
        idx = np.nonzero(s)[0]
        val[idx[win]] = dish.sky_value(Dr[idx[win]])
        r = idx[~win]
        if len(r) and p['reflections']:
            O2 = O[r] + te[r, None] * Dr[r]
            D2 = Dr[r] * np.array([1, 1, -1.0])
            O2[:, 2] -= 1e-6
            tf2, who2 = hit_bodies(O2, D2, bodies)
            te2, _ = dish.exit(O2, D2)
            f2 = tf2 < te2
            val[r] = np.where(f2, p['fish'], p['floor'])
            mirror_who[r[f2]] = who2[f2]
        elif len(r):
            val[r] = p['floor']
    return val, np.where(fish, who, -1), mirror_who


def fish_axes(heading):
    """Forward and right unit vectors (world x, y) of a fish heading (rad, ccw from +x)."""
    return np.array([np.cos(heading), np.sin(heading)]), np.array([np.sin(heading), -np.cos(heading)])


def render_eyes(dish, grid, eye, eye_mid, heading, z, bodies):
    """Images of both eyes. eye_mid: (x, y) world point midway between the eyes, heading rad, z eye height.
    -> dict L / R = image (n x n, NaN outside the disc), area = {(fish index, side): um^2 seen directly}."""
    from .eyes import eye_frame
    f, r = fish_axes(heading)
    R3 = np.array([[r[0], f[0], 0], [r[1], f[1], 0], [0, 0, 1.0]])           # fish frame -> world
    out = {'area': {}}
    for side in 'LR':
        E, _, _, _ = eye_frame(side, eye)
        Ew = np.array([eye_mid[0] + E[0] * r[0], eye_mid[1] + E[0] * r[1], z])
        ins = grid.inside
        Dw = grid.dirs[side][ins] @ R3.T
        val, who, mwho = trace(dish, np.broadcast_to(Ew, Dw.shape).copy(), Dw, bodies)
        img = np.full(ins.shape, np.nan)
        img[ins] = val
        dom = grid.domega[ins]
        for k in range(len(bodies)):
            a = float(np.sum(dom[who == k]) * grid.eye_radius_um ** 2)
            if a > 0:
                out['area'][(k, side)] = a
        out[side] = img
        W = np.full(ins.shape, -1)
        W[ins] = who
        out['who_' + side] = W
    return out


# ---------------------------------------------------------------------------------------------------------------
# Fast version: forward projection. Each body piece (elliptic capsule) is convex, so its image is the convex hull of
# its projected surface points; filled pieces of all fish give the silhouettes. Reflections = the same bodies mirrored
# in the surface plane, kept only outside the Snell window. Floor, wall and their reflections share one grey, and the
# window depends only on the view direction, so the background needs no tracing. Same output as render_eyes.
# ---------------------------------------------------------------------------------------------------------------
_RING = np.linspace(0, 2 * np.pi, 16, endpoint=False)
_EDGE = np.arange(4) / 4.0
_RING_SCALE = np.sqrt((2 * np.pi / 16) / np.sin(2 * np.pi / 16))   # 16-gon with the ellipse's area


def _piece_points(B):
    """Surface points (k, 98, 3) of each capsule: elliptical rings at each end and on its rounded caps, and the tips."""
    c, u, n = B['c'], B['u'], B['n']
    zz = np.array([0, 0, 1.0])
    half = (B['e'] * B['wr'])[:, None, None]
    ring = _RING_SCALE * (np.cos(_RING)[None, :, None] * B['wr'][:, None, None] * n[:, None, :]
                          + np.sin(_RING)[None, :, None] * B['hr'][:, None, None] * zz)
    ends = [c[:, None, :] + s * half * u[:, None, :] + ring for s in (-1, 1)]
    caps = [c[:, None, :] + s * (half + np.sin(al) * B['wr'][:, None, None]) * u[:, None, :] + np.cos(al) * ring
            for s in (-1, 1) for al in np.radians([30, 60])]               # rings on the rounded ends
    tips = [c[:, None, :] + s * (half + B['wr'][:, None, None]) * u[:, None, :] for s in (-1, 1)]
    return np.concatenate(ends + caps + tips, 1)


def render_eyes_fast(dish, grid, eye, eye_mid, heading, z, bodies):
    """Same as render_eyes, by forward projection. A pixel belongs to a piece if its centre is inside the piece's
    projected outline (as the ray tracer samples pixel centres)."""
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    from .eyes import eye_frame
    f, r = fish_axes(heading)
    R3 = np.array([[r[0], f[0], 0], [r[1], f[1], 0], [0, 0, 1.0]])
    n = grid.n
    half = np.radians(eye['eye_field_deg'] / 2)
    pts = [_piece_points(B) for B in bodies]
    mir = [p * np.array([1, 1, -1.0]) + np.array([0, 0, 2 * dish.D]) for p in pts]
    if not hasattr(grid, '_bg'):                                    # background depends only on view direction
        grid._bg = {}
    out = {'area': {}}
    for side in 'LR':
        E, a, h, _ = eye_frame(side, eye)
        Ew = np.array([eye_mid[0] + E[0] * r[0], eye_mid[1] + E[0] * r[1], z])
        aw, hw = R3 @ a, R3 @ h
        key = (side, dish.crit, dish.p['sky'], dish.p['sky_rim'], dish.p['rim_width_deg'], dish.p['floor'])
        if key not in grid._bg:
            D = grid.dirs[side]
            win = np.degrees(np.arccos(np.clip(D[..., 2], -1, 1))) < dish.crit
            bg = np.full((n, n), dish.p['floor'])
            bg[win] = dish.sky_value(D[win])
            bg[~grid.inside] = np.nan
            grid._bg[key] = (bg, win)
        bg, win = grid._bg[key]

        def _map(Q):
            v = Q - Ew
            d = np.linalg.norm(v, axis=-1)
            th = np.arccos(np.clip((v @ aw) / d, -1, 1))
            ph = np.arctan2(v[..., 2], v @ hw)
            return (th / half * np.cos(ph) + 1) * n / 2 - 0.5, (1 - th / half * np.sin(ph)) * n / 2 - 0.5

        def mask(P):
            m = np.zeros((n, n), bool)
            v = P - Ew                                                   # (pieces, points, 3)
            d = np.linalg.norm(v, axis=-1)
            th = np.arccos(np.clip((v @ aw) / d, -1, 1))
            ph = np.arctan2(v[..., 2], v @ hw)
            rho = th / half
            X = (rho * np.cos(ph) + 1) * n / 2 - 0.5
            Y = (1 - rho * np.sin(ph)) * n / 2 - 0.5
            for j in range(len(P)):
                if th[j].max() > np.radians(170) or th[j].min() > half + 0.05:   # singular near back pole / outside
                    continue
                xy = np.stack([X[j], Y[j]], 1)
                try:
                    hi = ConvexHull(xy).vertices
                except Exception:
                    continue
                # outline edges are straight in 3D, curved on the eye map: project 4 points along each edge
                Q = P[j][hi]
                Q = (Q[:, None, :] * (1 - _EDGE[None, :, None]) + np.roll(Q, -1, 0)[:, None, :] * _EDGE[None, :, None]).reshape(-1, 3)
                hv = np.stack(_map(Q), 1)
                c0, c1 = max(int(np.floor(hv[:, 0].min())), 0), min(int(np.ceil(hv[:, 0].max())), n - 1)
                r0, r1 = max(int(np.floor(hv[:, 1].min())), 0), min(int(np.ceil(hv[:, 1].max())), n - 1)
                if c1 < c0 or r1 < r0:
                    continue
                cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
                inside = Path(hv).contains_points(np.stack([cc.ravel(), rr.ravel()], 1)).reshape(cc.shape)
                m[r0:r1 + 1, c0:c1 + 1] |= inside
            return m

        img = bg.copy()
        if dish.p['reflections']:
            sin_max = np.cos(np.radians(dish.crit))                     # reflections: below the window edge
            ok = (grid.dirs[side][..., 2] < sin_max) & ~win & grid.inside
            for k in range(len(bodies)):
                img[mask(mir[k]) & ok] = dish.p['fish']
        who = np.full((n, n), -1)
        dist = [np.min(np.linalg.norm(p.reshape(-1, 3) - Ew, axis=1)) for p in pts]
        for k in np.argsort(dist)[::-1]:                                 # far to near: nearer fish cover farther
            who[mask(pts[k]) & grid.inside] = k
        img[who >= 0] = dish.p['fish']
        out[side] = img
        out['who_' + side] = who
        for k in range(len(bodies)):
            ar = float(np.sum(grid.domega[who == k]) * grid.eye_radius_um ** 2)
            if ar > 0:
                out['area'][(k, side)] = ar
    return out
