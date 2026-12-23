"""Eye geometry: age presets, eye position/axis in the fish frame, and the view direction of every retina pixel.

Fish frame (same as the reference retina model, tests/reference_retina_projection.py): origin midway between the eyes at floor level,
+y straight ahead, +x to the fish's right, +z up. Units cm.

Each eye is drawn as a disc in an azimuthal-equidistant map centred on the eye axis: the distance from the disc
centre is proportional to the angle from the eye axis (disc edge = half the eye's field). By default the disc is
drawn as the visual field (dorsal field up, nasal field toward the middle of the figure). With
retina_orientation=True it is flipped in both axes, as the lens inverts the image on the retina.
"""
import numpy as np

EYE_KEYS = ('eye_radius_um', 'eye_height_cm', 'eye_separation_cm', 'eye_axis_forward_deg', 'eye_field_deg')

# 7 dpf = the reference retina model (tests/reference_retina_projection.py, OPTS). 14 / 21 dpf are PLACEHOLDERS (copies of 7 dpf) until
# measured values are entered; the GUI marks them.
AGE_PRESETS = {
    '7 dpf': dict(eye_radius_um=450.0, eye_height_cm=0.3, eye_separation_cm=0.12, eye_axis_forward_deg=26.5,
                  eye_field_deg=163.0, note='reference retina model'),
    '14 dpf': dict(eye_radius_um=450.0, eye_height_cm=0.3, eye_separation_cm=0.12, eye_axis_forward_deg=26.5,
                   eye_field_deg=163.0, note='PLACEHOLDER: same as 7 dpf'),
    '21 dpf': dict(eye_radius_um=450.0, eye_height_cm=0.3, eye_separation_cm=0.12, eye_axis_forward_deg=26.5,
                   eye_field_deg=163.0, note='PLACEHOLDER: same as 7 dpf'),
}


def eye_frame(side, eye):
    """Eye centre E, axis a (unit), display-right h (unit), up z, in the fish frame.
    h = a x z: for the left eye that points forward (nasal), for the right eye backward (temporal), so in a
    left|right layout the nasal fields face each other."""
    sgn = -1.0 if side == 'L' else 1.0
    E = np.array([sgn * eye['eye_separation_cm'] / 2, 0.0, eye['eye_height_cm']])
    f = np.radians(eye['eye_axis_forward_deg'])
    a = np.array([sgn * np.cos(f), np.sin(f), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    return E, a, np.cross(a, z), z


class EyeGrid:
    """View directions and solid angle of every pixel of an n x n disc image (row 0 = top = dorsal field)."""

    def __init__(self, eye, n):
        self.n = n
        half = np.radians(eye['eye_field_deg'] / 2)
        u = (np.arange(n) + 0.5) / n * 2 - 1
        U, V = np.meshgrid(u, -u)
        rho = np.hypot(U, V)
        self.inside = rho <= 1
        th = rho * half
        ph = np.arctan2(V, U)
        pix = 2.0 / n * half                                                   # rad per pixel along a radius
        self.domega = pix ** 2 * np.where(th > 1e-12, np.sin(th) / np.maximum(th, 1e-12), 1.0)   # sr per pixel
        self.eye_radius_um = eye['eye_radius_um']
        self.dirs, self.origin = {}, {}
        for side in 'LR':
            E, a, h, z = eye_frame(side, eye)
            D = (np.cos(th)[..., None] * a + np.sin(th)[..., None] * (np.cos(ph)[..., None] * h + np.sin(ph)[..., None] * z))
            self.dirs[side], self.origin[side] = D, E
