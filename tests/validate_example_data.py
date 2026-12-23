"""The shipped example data work end to end, as a new user would use them:
1. the dish scene opens (movie found through its relative path), renders, and exports a short MP4 in parallel;
2. the tracks .mat imports (file's fps, compass heading) and agrees with the scene's trajectories;
3. the same tracks drive a bottom-projection scene (fish 1 watching the others as flat silhouettes) that renders.
Usage: python tests/validate_example_data.py [out folder for the MP4]"""
import os, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from retina_app import scene as S
from retina_app.render import Renderer, export_mp4

D = os.path.join(ROOT, 'example_data', 'group_21dpf')


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
    sc = S.load_scene(os.path.join(D, 'dish_5fish_21dpf.json'))
    assert os.path.isfile(sc['video']['path']), sc['video']['path']
    from retina_app.video import VideoSource
    src = VideoSource(sc['video']['path'])
    n = int(sc['duration_s'] * sc['video']['fps']) - 1
    im = src.frame(n)
    assert im is not None and im.shape[0] == im.shape[1] == 1008, getattr(im, 'shape', None)
    R = Renderer()
    for t in (0.0, 5.0, 9.9):
        fr = R.render(sc, t)
        assert np.isfinite(fr['L']).any() and fr['area'], t
    print('dish scene: movie found, %d frames; fish seen at t = 9.9 s: %s'
          % (n + 1, sorted({k[0] for k in fr['area']})))
    # tracks .mat
    F = S.read_fish_mat(os.path.join(D, 'tracks_5fish_21dpf.mat'), 'x_cm', 'y_cm', 'heading_deg')
    assert sorted(F) == [1, 2, 3, 4, 5], sorted(F)
    tr = sc['fish']['trajectory']
    assert np.allclose(F[1]['x_cm'], tr['x_cm']) and np.allclose(F[1]['t'], tr['t'])
    dh = (np.asarray(F[1]['heading_deg']) - tr['heading_deg'] + 180) % 360 - 180
    assert np.abs(dh).max() < 1e-6
    print('tracks .mat: 5 fish x %d samples at %.0f fps, same as the scene' % (len(F[1]['t']), 1 / np.diff(F[1]['t']).mean()))
    # bottom projection from the same tracks
    b = S.default_scene(); b['duration_s'] = 10.0
    S.import_fish_tracks(b, F, observer=1, body_length_cm=1.1, body_width_cm=0.18)
    fr = Renderer().render(b, 3.0)
    assert fr['area'], 'no fish seen on the bottom rig'
    print('bottom rig from the tracks: fish seen at t = 3 s: %s' % sorted({k[0] for k in fr['area']}))
    # parallel export of 2 s
    sc['duration_s'] = 2.0
    p = os.path.join(out, 'example_dish_2s.mp4')
    t0 = time.time(); export_mp4(sc, p)
    import imageio
    r = imageio.get_reader(p); nf = r.count_frames(); r.close()
    assert nf == len(np.arange(0, 2.0 + 1e-9, 1.0 / sc['fps'])), nf
    print('MP4 export: %d frames in %.0f s -> %s' % (nf, time.time() - t0, p))
    print('example data test passed')


if __name__ == '__main__':
    main()
