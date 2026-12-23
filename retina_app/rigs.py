"""Projection rigs: where each eye's view rays meet the screen.

rig.trace(grid, side, pose, eye) -> dict with 'ok' (pixel sees the screen) plus the hit coordinates each stimulus
frame needs:
  bottom: 'fish' = (X, Y) in the fish frame, 'arena' = (X, Y) in the arena frame (cm)
  bowl  : 'bowl' = S, points on the bowl's outer surface (..., 3), bowl frame (cm)
  cylinder: 'cylinder' = points on the cylinder wall; screen: 'screen' = points on the flat screen

Bottom: flat screen in the floor plane, straight rays (as the reference retina model).
Bowl: water-filled acrylic hemisphere, opening up. Bowl frame: sphere centre at the origin, rim plane z = 0, +z up,
x / y = arena frame (fish heading 90 = +y). The image is on the OUTER surface. Ray: eye -> water -> inner surface
(refraction water/acrylic, optional) -> outer surface. Same model as tests/reference_bowl_geometry.py,
without the projector. The eye sits eye_height above the inner floor directly below it, so a free-swimming fish follows the
curved floor. Rays leaving above the rim see no screen.
Cylinder: water-filled acrylic cylinder, vertical axis, flat floor at z = 0 (not a screen). Cylinder frame: axis at the
origin, x / y = arena frame. The fish sits on the floor plane (eye at eye_height); the image is on the OUTER surface of
the wall. Ray: eye -> water -> inner wall (refraction water/acrylic, optional) -> outer wall. Rays that hit the floor
first, or leave above the wall top, see no screen. The water surface is not modelled (water fills the cylinder).
Flat screen: vertical acrylic wall (tank side) with the image on its outer surface; flat floor at z = 0 (not a
screen). The screen faces the arena centre: its inner (water-side) surface is screen_distance_cm from the arena
centre, in the direction screen_az_deg (ccw from +x; 90 = in front of a fish at the centre with heading 90).
Screen frame: screen_x_cm along the screen (+ = to the right as seen from the water), height_cm above the floor.

Surface rigs (bowl, cylinder, screen) also place their own stimuli: place(stim, t) -> P, local(P, S) -> (l1, l2)
local coordinates (cm along the surface; l1 = long axis), outline3d(P, stim) -> (n, 3) outline on the surface.
"""
import numpy as np
from .eyes import eye_frame

RIG_TYPES = {'bottom': 'bottom projection (flat screen below)', 'bowl': 'bowl (acrylic hemisphere)',
             'cylinder': 'cylinder wall (fish inside)', 'screen': 'flat side screen',
             'dish': 'real fish in a dish (free swimming, 3D bodies)'}
RIG_FRAMES = {'bottom': ('fish', 'arena'), 'bowl': ('bowl',), 'cylinder': ('cylinder',), 'screen': ('screen',),
              'dish': ('arena',)}          # dish: only fish stimuli (neighbours), as 3D bodies (arena3d.py)
SURFACE_FRAMES = ('bowl', 'cylinder', 'screen')


def fish_to_arena(pose, X, Y):
    x0, y0, hd = pose
    r = np.radians(hd - 90.0)
    return x0 + np.cos(r) * X - np.sin(r) * Y, y0 + np.sin(r) * X + np.cos(r) * Y


class BottomScreen:
    def __init__(self, rig):
        self.rig = rig

    def trace(self, g, side, pose, eye):
        E, D = g.origin[side], g.dirs[side]
        dz = D[..., 2]
        ok = (dz < -1e-9) & g.inside
        t = np.where(ok, -E[2] / np.where(ok, dz, -1.0), np.nan)
        X, Y = E[0] + t * D[..., 0], E[1] + t * D[..., 1]
        Xa, Ya = fish_to_arena(pose, X, Y)
        ok &= np.hypot(Xa, Ya) <= self.rig['arena_diameter_cm'] / 2
        return {'ok': ok, 'fish': (X, Y), 'arena': (Xa, Ya)}


def _sphere_exit(o, d, R):
    b = np.sum(o * d, -1)
    c = np.sum(o * o, -1) - R ** 2
    return o + (-b + np.sqrt(np.maximum(b * b - c, 0)))[..., None] * d


def _refract(d, n, n1, n2):
    cosi = -np.sum(d * n, -1)
    n = np.where((cosi < 0)[..., None], -n, n)
    cosi = np.abs(cosi)
    eta = n1 / n2
    k = 1 - eta ** 2 * (1 - cosi ** 2)
    out = eta * d + (eta * cosi - np.sqrt(np.clip(k, 0, None)))[..., None] * n
    return out / np.linalg.norm(out, axis=-1, keepdims=True), k < 0


class BowlScreen:
    def __init__(self, rig):
        self.rig = rig
        self.Ro = rig['bowl_outer_diameter_cm'] / 2
        self.Ri = self.Ro - rig['bowl_wall_cm']

    def eye_world(self, side, pose, eye):
        """Eye centre and axis in the bowl frame."""
        E, a, _, _ = eye_frame(side, eye)
        x, y = fish_to_arena(pose, E[0], E[1])
        r = np.hypot(x, y)
        if r > self.Ri - 0.05:
            raise ValueError('%s eye %.2f cm from the bowl axis: outside the bowl' % (side, r))
        z = -np.sqrt(self.Ri ** 2 - r ** 2) + eye['eye_height_cm']
        if z >= 0:
            raise ValueError('eye above the rim')
        return np.array([x, y, z]), self.rotate(pose, a)

    @staticmethod
    def rotate(pose, D):
        r = np.radians(pose[2] - 90.0)
        c, s = np.cos(r), np.sin(r)
        return np.stack([c * D[..., 0] - s * D[..., 1], s * D[..., 0] + c * D[..., 1], D[..., 2]], -1)

    def trace(self, g, side, pose, eye):
        E, _ = self.eye_world(side, pose, eye)
        D = self.rotate(pose, g.dirs[side])
        o = np.broadcast_to(E, D.shape)
        Si = _sphere_exit(o, D, self.Ri)
        if self.rig.get('refraction', True):
            dw, tir = _refract(D, Si / self.Ri, self.rig['n_water'], self.rig['n_wall'])
        else:
            dw, tir = D, np.zeros(D.shape[:-1], bool)
        S = _sphere_exit(Si, dw, self.Ro)
        ok = g.inside & (Si[..., 2] < 0) & ~tir
        return {'ok': ok, 'bowl': S, 'dirs_world': D, 'eye_world': E}

    def place(self, stim, t):
        from . import scene as SC
        return SC.placement_bowl(stim, t, self.Ro)

    def local(self, P, S):
        from . import scene as SC
        return SC.bowl_local(P, S)

    def outline3d(self, P, stim):
        from . import scene as SC
        return SC.bowl_outline(P, stim)


def _flat_eye(side, pose, eye):
    """Eye centre (world, z = eye height above the flat floor) for the floor rigs (cylinder, screen)."""
    E, _, _, _ = eye_frame(side, eye)
    x, y = fish_to_arena(pose, E[0], E[1])
    return np.array([x, y, eye['eye_height_cm']])


def _cyl_exit(o, d, R):
    """Exit point of rays starting inside an infinite vertical cylinder of radius R (axis = z)."""
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = o[..., 0] * d[..., 0] + o[..., 1] * d[..., 1]
    c = o[..., 0] ** 2 + o[..., 1] ** 2 - R ** 2
    t = (-b + np.sqrt(np.maximum(b * b - a * c, 0))) / np.maximum(a, 1e-300)
    t = np.where(a > 1e-12, t, np.nan)
    return o + t[..., None] * d, t


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _local_place(stim, t, key):
    """Centre (u0, z0), long-axis angle g and half axes of a stimulus on an unrolled surface (u = horizontal)."""
    from . import scene as SC
    a, b = SC.half_axes(stim)
    v = SC.interp(stim, t)
    return {'u0': v[key], 'z0': v['height_cm'], 'g': np.radians(v['angle_deg']), 'a': a, 'b': b}


def _to_local(P, du, dz):
    c, s = np.cos(P['g']), np.sin(P['g'])
    return c * du + s * dz, -s * du + c * dz


def _from_local(P, stim):
    from . import scene as SC
    O = SC.local_outline(stim, 120)
    c, s = np.cos(P['g']), np.sin(P['g'])
    return c * O[:, 0] - s * O[:, 1], s * O[:, 0] + c * O[:, 1]           # du, dz


class CylinderScreen:
    """Fish inside a vertical acrylic cylinder; image on the wall's outer surface (see the module docstring)."""

    def __init__(self, rig):
        self.rig = rig
        self.Ri = rig['cyl_inner_radius_cm']
        self.Ro = self.Ri + rig['cyl_wall_cm']
        self.H = rig['cyl_height_cm']

    def trace(self, g, side, pose, eye):
        E = _flat_eye(side, pose, eye)
        if np.hypot(E[0], E[1]) > self.Ri - 0.02:
            raise ValueError('%s eye outside the cylinder' % side)
        D = BowlScreen.rotate(pose, g.dirs[side])
        o = np.broadcast_to(E, D.shape)
        Si, _ = _cyl_exit(o, D, self.Ri)
        n = np.zeros_like(Si)
        n[..., :2] = Si[..., :2] / self.Ri
        if self.rig.get('refraction', True):
            dw, tir = _refract(D, n, self.rig['n_water'], self.rig['n_wall'])
        else:
            dw, tir = D, np.zeros(D.shape[:-1], bool)
        S, _ = _cyl_exit(Si, dw, self.Ro)
        floor_first = (D[..., 2] < 0) & (Si[..., 2] < 0)                   # the ray meets the floor before the wall
        ok = (g.inside & ~tir & ~floor_first & np.isfinite(S[..., 0]) & (S[..., 2] >= 0) & (S[..., 2] <= self.H))
        return {'ok': ok, 'cylinder': S, 'dirs_world': D, 'eye_world': E}

    def place(self, stim, t):
        P = _local_place(stim, t, 'cyl_az_deg')
        P['u0'] = np.radians(P['u0'])
        return P

    def local(self, P, S):
        du = _wrap(np.arctan2(S[..., 1], S[..., 0]) - P['u0']) * self.Ro   # arc length along the wall
        return _to_local(P, du, S[..., 2] - P['z0'])

    def outline3d(self, P, stim):
        du, dz = _from_local(P, stim)
        az = P['u0'] + du / self.Ro
        return np.column_stack([self.Ro * np.cos(az), self.Ro * np.sin(az), P['z0'] + dz])


class FlatScreen:
    """Vertical flat screen (tank wall); image on its outer surface (see the module docstring)."""

    def __init__(self, rig):
        self.rig = rig
        az = np.radians(rig['screen_az_deg'])
        self.n = np.array([np.cos(az), np.sin(az), 0.0])                   # from the arena centre toward the screen
        self.u = np.array([np.sin(az), -np.cos(az), 0.0])                  # along the screen, right as seen from the water
        self.d = rig['screen_distance_cm']
        self.do = self.d + rig['screen_wall_cm']
        self.W, self.H = rig['screen_width_cm'], rig['screen_height_cm']

    def trace(self, g, side, pose, eye):
        E = _flat_eye(side, pose, eye)
        if E @ self.n > self.d - 0.02:
            raise ValueError('%s eye beyond the screen' % side)
        D = BowlScreen.rotate(pose, g.dirs[side])
        dn = D @ self.n
        fw = dn > 1e-12
        ti = np.where(fw, (self.d - E @ self.n) / np.where(fw, dn, 1), np.nan)
        Si = E + ti[..., None] * D
        if self.rig.get('refraction', True):
            dw, tir = _refract(D, np.broadcast_to(self.n, D.shape), self.rig['n_water'], self.rig['n_wall'])
        else:
            dw, tir = D, np.zeros(D.shape[:-1], bool)
        dwn = dw @ self.n
        to = (self.do - self.d) / np.where(dwn > 1e-12, dwn, 1)
        S = Si + to[..., None] * dw
        floor_first = (D[..., 2] < 0) & (Si[..., 2] < 0)
        ok = (g.inside & fw & ~tir & ~floor_first & np.isfinite(S[..., 0]) & (S[..., 2] >= 0)
              & (S[..., 2] <= self.H) & (np.abs(S @ self.u) <= self.W / 2))
        return {'ok': ok, 'screen': S, 'dirs_world': D, 'eye_world': E}

    def place(self, stim, t):
        return _local_place(stim, t, 'screen_x_cm')

    def local(self, P, S):
        return _to_local(P, S @ self.u - P['u0'], S[..., 2] - P['z0'])

    def outline3d(self, P, stim):
        du, dz = _from_local(P, stim)
        return self.do * self.n + (P['u0'] + du)[:, None] * self.u + (P['z0'] + dz)[:, None] * np.array([0, 0, 1.0])


def make_dish(rig):
    from .arena3d import Dish
    return Dish(water_radius_cm=rig['dish_water_radius_cm'], water_depth_cm=rig['dish_depth_cm'],
                wall_radius_cm=rig['dish_wall_radius_cm'], fish_z_cm=rig['dish_fish_z_cm'], floor=rig['dish_floor'],
                fish=rig['dish_fish'], reflections=rig['dish_reflections'], n_water=rig['n_water'])


def make_rig(rig):
    if rig['type'] == 'bottom':
        return BottomScreen(rig)
    if rig['type'] == 'bowl':
        return BowlScreen(rig)
    if rig['type'] == 'cylinder':
        return CylinderScreen(rig)
    if rig['type'] == 'screen':
        return FlatScreen(rig)
    if rig['type'] == 'dish':
        return make_dish(rig)
    raise ValueError('rig type %r not implemented yet' % rig['type'])
