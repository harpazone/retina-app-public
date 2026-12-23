"""Checks of the dish rig and the camera-video panel.

1. Dish rig: the Renderer's images equal a direct arena3d.render_eyes_fast call with the same bodies.
2. Video crop: synthetic movies with a dark spot at known places.
   - whole-arena movie: a spot at the fish's eyes lands in the crop centre; a spot 0.5 cm ahead of the fish lands
     above the centre (head up), for several headings;
   - fish-centred (ROI) movie: a spot right of the movie centre (arena +x) appears ahead in the crop when the fish
     faces +x, and to the left when it faces -y... (rotation check);
   - movie frame = round((t + offset_s) * fps).
Usage: python tests/validate_dish_video.py
"""
import os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S, arena3d as A3
from retina_app.render import Renderer, dish_bodies, _downsample
from retina_app.rigs import make_rig
from retina_app import video as V


def dish_check():
    sc = S.default_scene()
    sc['rig']['type'] = 'dish'
    sc['fish'].update(body_length_cm=1.1, body_width_cm=0.18)
    sc['fish']['pose'] = {'x_cm': 0.5, 'y_cm': -0.3, 'heading_deg': 40.0}
    for k, (x, y, a) in enumerate([(1.2, 0.4, 200.0), (-0.6, 0.9, 10.0), (0.4, -1.5, 95.0)]):
        st = S.new_stimulus('fish', frame='arena', name='n%d' % k)
        st.update(on=[], body_length_cm=1.1, body_width_cm=0.18, anchor_frac=S.FISH_CENTROID,
                  path=[{'t': 0.0, 'x_cm': x, 'y_cm': y, 'angle_deg': a}])
        sc['stimuli'].append(st)
    R = Renderer()
    fr = R.render(sc, 0.0)
    dish = make_rig(sc['rig'])
    bodies, names = dish_bodies(sc, dish, fr['placed'])
    z = dish.body_z(0.5, -0.3, 0.12 * 1.1)
    ref = A3.render_eyes_fast(dish, R.grid, sc['fish']['eye'], (0.5, -0.3), np.radians(40.0), z, bodies)
    for side in 'LR':
        a, b = np.nan_to_num(fr[side], nan=-1), np.nan_to_num(_downsample(ref[side], R.ss), nan=-1)
        assert np.array_equal(a, b), side
    seen = {k: round(v) for k, v in fr['area'].items()}
    assert len(seen) >= 2, seen
    print('dish rig = arena3d: identical images; areas', seen)


def write_movie(path, frames, fps):
    import imageio
    w = imageio.get_writer(path, fps=fps, codec='libx264', quality=10, macro_block_size=16)
    for f in frames:
        w.append_data(np.repeat(f[..., None], 3, 2))
    w.close()


def spot(shape, row, col, r=6):
    img = np.full(shape, 220, np.uint8)
    R, C = np.mgrid[:shape[0], :shape[1]]
    img[(R - row) ** 2 + (C - col) ** 2 <= r * r] = 20
    return img


def darkest(c):
    """Centre of the dark spot (x right, y up, in crop half widths)."""
    rr, cc = np.nonzero(c < (c.min() + np.median(c)) / 2)
    n = c.shape[0]
    return (cc.mean() + 0.5) / n * 2 - 1, 1 - (rr.mean() + 0.5) / n * 2


def video_check(tmp):
    ppc, cx, cy = 40.0, 159.5, 119.5                                   # 320 x 240 px whole-arena movie
    sc = S.default_scene()
    # whole arena: frame i has a spot at the eyes of a fish at (1, -0.5) cm (frame 0) or 0.5 cm ahead of it (frame 1)
    hd = 30.0
    h = np.radians(hd)
    pts = [(1.0, -0.5), (1.0 + 0.5 * np.cos(h), -0.5 + 0.5 * np.sin(h))]
    frames = [spot((240, 320), cy - y * ppc, cx + x * ppc) for x, y in pts]
    p = os.path.join(tmp, 'arena.mp4')
    write_movie(p, frames, 10)
    sc['video'] = dict(V.DEFAULT_VIDEO, path=p, kind='arena', fps=10, offset_s=0.0, px_per_cm=ppc, cx_px=cx, cy_px=cy,
                       crop_halfwidth_cm=1.0)
    src = V.VideoSource(p)
    x0, y0 = darkest(V.crop(sc, 0.0, (1.0, -0.5, hd), src, 201))
    x1, y1 = darkest(V.crop(sc, 0.1, (1.0, -0.5, hd), src, 201))      # t = 0.1 s -> frame 1
    assert abs(x0) < 0.05 and abs(y0) < 0.05, (x0, y0)
    assert abs(x1) < 0.05 and abs(y1 - 0.5) < 0.05, (x1, y1)
    sc['video']['offset_s'] = 0.1                                      # movie time = t + 0.1 -> frame 1 at t = 0
    x2, y2 = darkest(V.crop(sc, 0.0, (1.0, -0.5, hd), src, 201))
    assert abs(y2 - 0.5) < 0.05, (x2, y2)
    src.close()
    print('whole-arena movie: spot at the eyes -> centre (%.2f, %.2f); 0.5 cm ahead -> (%.2f, %.2f); offset ok' % (x0, y0, x1, y1))
    # fish-centred movie: spot 0.4 cm toward arena +x from the movie centre
    p = os.path.join(tmp, 'roi.mp4')
    write_movie(p, [spot((160, 160), 79.5, 79.5 + 0.4 * ppc)], 10)
    sc['video'] = dict(V.DEFAULT_VIDEO, path=p, kind='fish', fps=10, px_per_cm=ppc, crop_halfwidth_cm=1.0)
    src = V.VideoSource(p)
    for hd, want in ((0.0, (0, 0.4)), (90.0, (0.4, 0)), (-90.0, (-0.4, 0)), (180.0, (0, -0.4))):
        x, y = darkest(V.crop(sc, 0.0, (5.0, 5.0, hd), src, 201))      # pose position is ignored for ROI movies
        assert abs(x - want[0]) < 0.05 and abs(y - want[1]) < 0.05, (hd, x, y, want)
    src.close()
    print('fish-centred movie: arena +x appears ahead (heading 0), right (90), left (-90), behind (180)')
    src = V.VideoSource(p)
    ov = V.body_overlay(V.crop(sc, 0.0, (0, 0, 0.0), src, 201))
    src.close()
    assert ov[..., 3].max() == 0, 'overlay should drop a spot that is not at the centre'
    print('body overlay keeps only the blob at the crop centre')


if __name__ == '__main__':
    dish_check()
    tmp = tempfile.mkdtemp()
    video_check(tmp)
    print('dish / video test passed')
