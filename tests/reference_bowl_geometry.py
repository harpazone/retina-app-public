# ==== REFERENCE BOWL GEOMETRY: an independent ray tracer for the bowl rig, used by tests/validate_bowl.py ====
# Rear projection onto a water-filled hemispherical bowl (opening up), fish in an
# agarose drop on the bowl floor (agarose ~ water: no refraction at the drop).
# Frame (mm): bowl sphere centre at the origin, rim plane z = 0, +z up.
# x / y = the projection plane frame (fish heading +y by default,
# positive azimuth = left = -x). Projector = pinhole straight below the bowl
# (45 deg mirror unfolded). Everything drawn is given on the REFERENCE PLANE:
# the horizontal plane touching the bowl's lowest outer point (z = -R_outer),
# which is the plane on which the projector is calibrated (cm <-> pixels).
# Eye model as tests/reference_retina_projection.py: optical axis horizontal,
# EYE_AXIS_FWD deg forward of lateral, EYE_FIELD deg field, eyes EYE_SEP apart.
import numpy as _np

BOWL_DEFAULTS = dict(
    bowl_outer_diameter_mm=59.0,  # outer diameter (the image lands on the outer surface)
    wall_mm=1.0,                  # acrylic wall
    n_water=1.333, n_wall=1.49,
    # fish position: default values; pass fish_x_mm etc. to Bowl() to change them.
    eye_height_mm=4.0,            # eye centre above the inner bowl floor directly below it
    fish_x_mm=0.0,                # midpoint between the eyes, relative to the bowl axis (+x = right of +y heading)
    fish_y_mm=0.0,                # (+y = the default heading direction)
    fish_heading_deg=90.0,        # direction the fish faces in the plane frame (90 = +y)
    eye_sep_mm=1.2, eye_axis_fwd_deg=26.5, eye_field_deg=163.0,
    proj_dist_mm=275.0,           # projector lens (pinhole) -> reference plane, optical path via the mirror
    proj_x_mm=0.0, proj_y_mm=0.0, # lens position relative to the bowl axis (for offset-projection lenses)
    light_top_mm=0.0,             # the projector light reaches the wall only up to this far below the rim (measured)
)


class Bowl:
    def __init__(self, **kw):
        p = dict(BOWL_DEFAULTS); p.update(kw)
        bad = set(kw) - set(BOWL_DEFAULTS)
        if bad:
            raise ValueError('unknown bowl parameters: %s' % sorted(bad))
        self.p = p
        self.Ro = p['bowl_outer_diameter_mm'] / 2.0
        self.Ri = self.Ro - p['wall_mm']
        self.P = _np.array([p['proj_x_mm'], p['proj_y_mm'], -self.Ro - p['proj_dist_mm']])
        h = _np.radians(p['fish_heading_deg'])
        self.fwd = _np.array([_np.cos(h), _np.sin(h), 0.0])
        self.left = _np.array([-_np.sin(h), _np.cos(h), 0.0])
        c = _np.array([p['fish_x_mm'], p['fish_y_mm']])
        self.eyes = {}
        for side, s in (('L', 1.0), ('R', -1.0)):
            xy = c + s * p['eye_sep_mm'] / 2 * self.left[:2]
            r = _np.hypot(*xy)
            if r > self.Ri - 2:
                raise ValueError('eye %.1f mm from the bowl axis: too close to the wall' % r)
            z = -_np.sqrt(self.Ri ** 2 - r ** 2) + p['eye_height_mm']
            a = _np.radians(p['eye_axis_fwd_deg'])
            axis = _np.cos(a) * s * self.left + _np.sin(a) * self.fwd
            self.eyes[side] = (_np.array([xy[0], xy[1], z]), axis)

    # ---- directions -------------------------------------------------------
    def direction(self, side, az_deg, el_deg):
        """Eye-centred azimuth (deg from straight ahead, + = left) and elevation
        (deg, + = up) -> world unit vectors. Same convention for both eyes."""
        az = _np.radians(_np.asarray(az_deg, float)); el = _np.radians(_np.asarray(el_deg, float))
        h = _np.cos(az)[..., None] * self.fwd + _np.sin(az)[..., None] * self.left
        return _np.cos(el)[..., None] * h + _np.sin(el)[..., None] * _np.array([0, 0, 1.0])

    @staticmethod
    def cone(u, half_deg, n):
        """n directions on a cone of half-angle half_deg around unit vector u."""
        a = _np.cross(u, [0, 0, 1.0])
        a = a / max(_np.linalg.norm(a), 1e-12) if _np.linalg.norm(a) > 1e-9 else _np.array([1.0, 0, 0])
        b = _np.cross(u, a)
        t = _np.linspace(0, 2 * _np.pi, n, endpoint=False)
        r = _np.radians(half_deg)
        return _np.cos(r) * u + _np.sin(r) * (_np.cos(t)[:, None] * a + _np.sin(t)[:, None] * b)

    # ---- tracing ----------------------------------------------------------
    @staticmethod
    def _refract(d, n, n1, n2):
        cosi = -_np.sum(d * n, 1)
        flip = cosi < 0
        n = _np.where(flip[:, None], -n, n); cosi = _np.abs(cosi)
        eta = n1 / n2
        k = 1 - eta ** 2 * (1 - cosi ** 2)
        out = eta * d + (eta * cosi - _np.sqrt(_np.clip(k, 0, None)))[:, None] * n
        return out / _np.linalg.norm(out, axis=1, keepdims=True), k < 0

    @staticmethod
    def _sphere_exit(o, d, R):
        b = _np.sum(o * d, 1); c = _np.sum(o * o, 1) - R ** 2
        return o + (-b + _np.sqrt(b * b - c))[:, None] * d

    def trace(self, side, dirs, check_field=True):
        """Eye -> screen. Returns S (k,3) on the outer surface and ok (k,):
        hits the wall below the rim, lit by the projector, inside the eye's field."""
        E, axis = self.eyes[side]
        dirs = _np.atleast_2d(dirs)
        o = _np.repeat(E[None], len(dirs), 0)
        Si = self._sphere_exit(o, dirs, self.Ri)
        dw, tir = self._refract(dirs, Si / self.Ri, self.p['n_water'], self.p['n_wall'])
        S = self._sphere_exit(Si, dw, self.Ro)
        w = S - self.P
        lit = _np.sum(w * S, 1) < 0                         # projector ray meets the outer surface from outside
        infield = dirs @ axis >= _np.cos(_np.radians(self.p['eye_field_deg'] / 2))
        ok = (Si[:, 2] < 0) & (S[:, 2] < -self.p['light_top_mm']) & lit & ~tir
        if check_field:
            ok &= infield
        return S, ok

    def to_plane(self, S):
        """Screen points -> reference-plane coordinates (mm), as the projector draws them."""
        t = self.p['proj_dist_mm'] / (S[:, 2] - self.P[2])
        return self.P[:2] + t[:, None] * (S[:, :2] - self.P[:2])

    def cos_incidence(self, S):
        w = S - self.P; rho = _np.linalg.norm(w, axis=1)
        return -_np.sum(w / rho[:, None] * S / self.Ro, 1), rho

    # ---- patches ----------------------------------------------------------
    def patches(self, side, az_deg, el_deg, half_deg, n=40, check_field=True):
        """Vectorised patch(): m patches -> poly (m,n,2) mm, ok (m,), elong (m,),
        cosb (m,), rho (m,), S (m,n+1,3) (centre first)."""
        az = _np.atleast_1d(_np.asarray(az_deg, float)); el = _np.atleast_1d(_np.asarray(el_deg, float))
        m = len(az)
        U = self.direction(side, az, el)                                   # (m,3)
        A = _np.cross(U, [0, 0, 1.0]); nA = _np.linalg.norm(A, axis=1, keepdims=True)
        A = _np.where(nA > 1e-9, A / _np.maximum(nA, 1e-12), [1.0, 0, 0])
        B = _np.cross(U, A)
        t = _np.linspace(0, 2 * _np.pi, n, endpoint=False)
        r = _np.radians(half_deg)
        D = _np.cos(r) * U[:, None] + _np.sin(r) * (_np.cos(t)[None, :, None] * A[:, None] + _np.sin(t)[None, :, None] * B[:, None])
        D = _np.concatenate([U[:, None], D], 1).reshape(-1, 3)
        S, ok = self.trace(side, D, check_field)
        I = self.to_plane(S).reshape(m, n + 1, 2)
        ok = ok.reshape(m, n + 1).all(1)
        poly = I[:, 1:]
        q = poly - poly.mean(1, keepdims=True)
        C = _np.einsum('mni,mnj->mij', q, q) / n
        ev = _np.linalg.eigvalsh(C)
        S = S.reshape(m, n + 1, 3)
        cb, rho = self.cos_incidence(S[:, 0])
        elong = _np.sqrt(ev[:, 1] / _np.maximum(ev[:, 0], 1e-12))
        return dict(poly=poly, ok=ok, elong=elong, cosb=cb, rho=rho, S=S)

    def patch(self, side, az_deg, el_deg, half_deg, n=40, check_field=True):
        """Round patch of angular radius half_deg centred on (az, el) for that eye.
        Returns dict: poly (n,2) reference-plane outline (mm), centre (2,), ok (all
        outline rays valid), elong (max/min extent of the outline), cosb / rho
        (projector incidence at the centre), seen_by (eyes whose field contains
        any of it)."""
        u = self.direction(side, az_deg, el_deg)
        dirs = self.cone(u, half_deg, n)
        S, ok = self.trace(side, _np.vstack([u[None], dirs]), check_field)
        I = self.to_plane(S)
        poly = I[1:]
        c = poly.mean(0)
        q = poly - c
        ev = _np.linalg.eigvalsh(q.T @ q / len(q))
        cb, rho = self.cos_incidence(S[:1])
        return dict(poly=poly, centre=c, ok=bool(ok.all()), elong=float(_np.sqrt(ev[1] / max(ev[0], 1e-12))),
                    cosb=float(cb[0]), rho=float(rho[0]), S=S)

    def visible_to(self, side, S):
        """Fraction of screen points S that the given eye sees (inside its field, unobstructed)."""
        E, axis = self.eyes[side]
        V = S - E; V /= _np.linalg.norm(V, axis=1, keepdims=True)
        return float(_np.mean(V @ axis >= _np.cos(_np.radians(self.p['eye_field_deg'] / 2))))

    def surface_point(self, height_mm, azim_deg):
        """Point on the outer surface height_mm above its lowest point, at plane azimuth azim_deg (from +x)."""
        z = -self.Ro + height_mm
        r = _np.sqrt(max(self.Ro ** 2 - z ** 2, 0))
        a = _np.radians(azim_deg)
        return _np.array([r * _np.cos(a), r * _np.sin(a), z])
# ==== END BOWL GEOMETRY ====
