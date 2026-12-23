"""Image of a flat stimulus (on the floor/screen below the fish) on the retina.
Python port of a MATLAB retina model, with its ellipse geometry."""
import numpy as np

OPTS = dict(eye_height_cm=0.3, eye_radius_cm=0.045, eye_separation_cm=0.12,
            eye_axis_forward_deg=26.5, eye_field_deg=163.0)


def retina(P, inside, dA, side, o=OPTS):
    """P: outline points [x y] cm; inside: interior points [x y] cm, each covering dA cm^2.
    Fish frame: origin midway between the eyes, +y straight ahead, -x left. side 'L'/'R'."""
    sgn = -1.0 if side == 'L' else 1.0
    E = np.array([sgn * o['eye_separation_cm'] / 2, 0.0, o['eye_height_cm']])
    ax = np.array([sgn * np.cos(np.radians(o['eye_axis_forward_deg'])),
                   np.sin(np.radians(o['eye_axis_forward_deg'])), 0.0])
    half = o['eye_field_deg'] / 2
    er = o['eye_radius_cm'] * 1e4                                    # um
    # area = solid angle x r^2;  dOmega = cos(theta) dA / d^2, cos(theta) = eye height / d
    V = np.column_stack([inside, np.zeros(len(inside))]) - E
    d = np.linalg.norm(V, axis=1)
    seen = np.degrees(np.arccos(np.clip((V / d[:, None]) @ ax, -1, 1))) <= half
    omega = np.sum(o['eye_height_cm'] * dA / d[seen] ** 3)
    # height / width from the elevation / azimuth range of the visible outline
    V = np.column_stack([P, np.zeros(len(P))]) - E
    U = V / np.linalg.norm(V, axis=1)[:, None]
    el = np.degrees(np.arcsin(U[:, 2]))
    az = np.degrees(np.arctan2(U[:, 1], U[:, 0]))
    s = np.degrees(np.arccos(np.clip(U @ ax, -1, 1))) <= half
    if not s.any():
        return dict(area_um2=omega * er ** 2, height_um=0.0, width_um=0.0, elevation_deg=np.nan, visible=seen.mean())
    c = U[s].mean(axis=0)
    c_el = np.degrees(np.arcsin(c[2] / np.linalg.norm(c)))
    azs = (az[s] - np.degrees(np.arctan2(c[1], c[0])) + 180) % 360 - 180
    return dict(area_um2=omega * er ** 2,
                height_um=np.radians(el[s].max() - el[s].min()) * er,
                width_um=np.radians(azs.max() - azs.min()) * np.cos(np.radians(c_el)) * er,
                elevation_deg=c_el, visible=seen.mean())


def ellipse_on_screen(azimuth_deg, orientation_deg, major_cm, minor_cm, edge_distance_cm):
    """Ellipse outline + interior samples, in the reference conventions: long axis along
    the local y-axis rotated by orientation, fish -> stimulus direction at 90 + azimuth,
    nearest edge at edge_distance_cm from the origin."""
    a, b = major_cm / 2, minor_cm / 2
    th = np.linspace(0, 2 * np.pi, 720)
    o = np.radians(orientation_deg)
    R = np.array([[np.cos(o), -np.sin(o)], [np.sin(o), np.cos(o)]])
    outline = np.column_stack([b * np.cos(th), a * np.sin(th)]) @ R.T
    u = np.array([np.cos(np.radians(90 + azimuth_deg)), np.sin(np.radians(90 + azimuth_deg))])
    lo, hi = 0.0, edge_distance_cm + 2 * max(a, b) + 1
    for _ in range(50):                                              # centre distance giving the edge distance
        c = (lo + hi) / 2
        if np.min(np.linalg.norm(outline + c * u, axis=1)) < edge_distance_cm:
            lo = c
        else:
            hi = c
    step = min(a, b) / 40
    gx, gy = np.meshgrid(np.arange(-b, b + step / 2, step), np.arange(-a, a + step / 2, step))
    m = (gx / b) ** 2 + (gy / a) ** 2 <= 1
    inside = np.column_stack([gx[m], gy[m]]) @ R.T + hi * u
    return outline + hi * u, inside, np.pi * a * b / m.sum()


if __name__ == '__main__':
    # a small circle (0.1889 cm) and an ellipse pointing towards / across the fish at 55 deg, right eye
    for name, ori, maj, mnr in [('circle', 0, 0.1889, 0.1889), ('towards', -55, 0.6012, 0.15), ('across', 35, 0.3514, 0.15)]:
        P, Q, dA = ellipse_on_screen(-55, ori, maj, mnr, 0.825)
        r = retina(P, Q, dA, 'R')
        print('%-11s area %7.1f um2, height %5.1f um, width %6.1f um, elevation %5.1f deg, visible %.2f'
              % (name, r['area_um2'], r['height_um'], r['width_um'], r['elevation_deg'], r['visible']))
