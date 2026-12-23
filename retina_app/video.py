"""Camera video of the observing fish: a head-up crop around its eyes for each scene time.

scene['video'] = {
  'path': movie file (anything imageio / ffmpeg reads: mp4, avi, ...),
  'kind': 'arena'  = the whole arena is in view (e.g. the group-swimming camera): the crop is cut around the fish's
                     position, using the arena centre pixel and the scale;
          'fish'   = the movie is already centred on the fish (e.g. a region-of-interest movie): its centre pixel is
                     taken as the point given by 'center_point';
  'fps': movie frames per second (set it by hand when the file's header is wrong, e.g. some cameras store a nominal rate),
  'offset_s': movie time at scene t = 0 (movie frame = round((t + offset_s) * fps)),
  'px_per_cm': camera scale,
  'cx_px', 'cy_px': arena centre in the movie (pixels from the top-left, 0-based; 'arena' only),
  'center_point': 'eyes' | 'tracked' -- what the centre of a 'fish' movie is (the tracker's point or the eyes),
  'flip_y': True when image rows run downward while arena y runs up (the usual camera image),
  'crop_halfwidth_cm': half width of the crop (default 1),
  'overlay': True = draw the fish's own body from the movie in the top view (replaces the generic silhouette),
  'panel': True = also show the head-up movie crop as its own (fourth) panel; off by default, since the overlay
           already shows it in the top view}
Arena frame: x right, y up, cm from the arena centre; heading ccw from +x.
"""
import numpy as np

DEFAULT_VIDEO = {'path': '', 'kind': 'fish', 'fps': 30.0, 'offset_s': 0.0, 'px_per_cm': 100.0, 'cx_px': 0.0, 'cy_px': 0.0,
                 'center_point': 'eyes', 'flip_y': True, 'crop_halfwidth_cm': 1.0, 'overlay': True, 'panel': False}


def movie_path(sc):
    """The scene's camera movie, or None when there is none or the file is missing (e.g. a scene shared without its
    movie): the scene is then drawn without it."""
    import os
    p = (sc.get('video') or {}).get('path')
    return p if p and os.path.isfile(p) else None


def video_info(path):
    """(fps from the header, (width, height), number of frames or None)."""
    import imageio
    r = imageio.get_reader(path)
    m = r.get_meta_data()
    n = m.get('nframes')
    r.close()
    return float(m.get('fps') or 30.0), tuple(m.get('size') or (0, 0)), (n if n and np.isfinite(n) else None)


class VideoSource:
    """Reads frames by index; keeps the reader open and the last frame cached (sequential reads are fastest)."""

    def __init__(self, path):
        import imageio
        self.path = path
        self.r = imageio.get_reader(path)
        self._i, self._img = None, None

    def frame(self, i):
        i = max(int(i), 0)
        if i != self._i:
            try:
                img = self.r.get_data(i)
            except (IndexError, RuntimeError):
                return None
            self._i, self._img = i, (img[..., 1] if img.ndim == 3 else img).astype(float)   # grey: any channel
        return self._img

    def close(self):
        self.r.close()


def crop(sc, t, pose, src, n=300):
    """Head-up crop (n x n, rows from the top = ahead) of the movie around the observer's eyes at scene time t.
    pose = (x, y, heading_deg) of the eye midpoint. None if the frame is missing."""
    from scipy.ndimage import map_coordinates
    v = dict(DEFAULT_VIDEO, **sc['video'])
    img = src.frame(round((t + v['offset_s']) * v['fps']))
    if img is None:
        return None
    x0, y0, hd = pose
    h = np.radians(hd)
    f, r = np.array([np.cos(h), np.sin(h)]), np.array([np.sin(h), -np.cos(h)])
    hw, ppc = v['crop_halfwidth_cm'], v['px_per_cm']
    u = np.linspace(-hw, hw, n)
    U, V = np.meshgrid(u, u[::-1])                                     # U right, V ahead of the fish
    if v['kind'] == 'arena':
        cx, cy, ox, oy = v['cx_px'], v['cy_px'], x0, y0
    else:                                                              # movie centred on the fish
        cy, cx = (img.shape[0] - 1) / 2, (img.shape[1] - 1) / 2
        ox = oy = 0.0
        if v['center_point'] == 'tracked':                             # movie centre = tracked point behind the eyes
            fsh = sc['fish']
            from .scene import EYE_FRAC, FISH_CENTROID
            k = (fsh.get('track_point_frac', FISH_CENTROID) - EYE_FRAC) * fsh.get('body_length_cm', 0.5)
            ox, oy = k * f
    X = ox + U * r[0] + V * f[0]
    Y = oy + U * r[1] + V * f[1]
    col = cx + X * ppc
    row = cy - Y * ppc if v['flip_y'] else cy + Y * ppc
    r0, c0 = max(int(row.min()) - 2, 0), max(int(col.min()) - 2, 0)     # only the window around the fish
    sub = img[r0:int(row.max()) + 3, c0:int(col.max()) + 3]
    if sub.size == 0:
        return None
    return map_coordinates(sub, [row - r0, col - c0], order=1, cval=float(np.median(sub)))


def body_overlay(crop_img, color=(0.106, 0.620, 0.467)):
    """RGBA of the fish's body from a head-up crop: pixels that differ from the background in the fish's direction
    (the centre of the crop is on the fish, so its contrast sign tells whether the fish is darker or brighter)."""
    c = crop_img
    med = float(np.median(c))
    m = c.shape[0]
    k = max(m // 30, 2)
    centre = float(np.mean(c[m // 2 - k:m // 2 + k + 1, m // 2 - k:m // 2 + k + 1]))
    if centre >= med:
        v = (c - med) / max(float(c.max()) - med, 1e-6)
    else:
        v = (med - c) / max(med - float(c.min()), 1e-6)
    alpha = np.clip((v - 0.15) / 0.5, 0, 1)                           # drop camera noise, solid body
    from scipy.ndimage import label, binary_dilation
    lab, n = label(alpha > 0.2)                                       # keep only the blob at the centre (this fish,
    ids = np.unique(lab[m // 2 - k:m // 2 + k + 1, m // 2 - k:m // 2 + k + 1])   # not neighbours in the crop)
    ids = ids[ids > 0]
    keep = binary_dilation(np.isin(lab, ids), iterations=2) if len(ids) else np.zeros(c.shape, bool)
    rgba = np.zeros(c.shape + (4,))
    rgba[..., :3] = color
    rgba[..., 3] = alpha * keep
    return rgba
