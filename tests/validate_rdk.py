"""Random-dot kinematogram (shape "rdk") checks: fixed roles with a limited lifetime.

1. Dots are still between updates (all motion is apparent motion).
2. Coherence = the exact fraction of signal dots at every update.
3. Roles are fixed for a dot's life; living signal dots step exactly speed / update_hz along the motion direction;
   living noise dots step the same distance in their own fixed direction ('direction'), the same distance in some
   direction ('walk'), or jump anywhere ('replot').
4. Lifetime (ms -> N updates): every dot lives exactly N updates, then reappears at age 0 (no limit: never).
5. Any frame drawn on its own (random access, other order, fresh cache) equals the frame reached in sequence.
6. The pixel mask equals a brute-force distance test (including dots that wrap around the field edge).
7. Render time on the bottom rig, 1000 dots.
Usage: python tests/validate_rdk.py
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S
from retina_app.render import Renderer


def disp(st, a, b):
    """Displacement b - a with the field's wrap-around."""
    W, H = st['major_cm'], st['minor_cm']
    return np.mod(b - a + [W / 2, H / 2], [W, H]) - [W / 2, H / 2]


def main():
    st = S.new_stimulus('rdk', frame='arena')
    st.update(n_dots=2000)
    hz = st['update_hz']
    a, b = S.rdk_dots(st, 2.0 / hz + 0.01), S.rdk_dots(st, 2.0 / hz + 0.9 / hz)
    assert np.array_equal(a, b)
    print('dots still within an update interval: ok')
    for c, ms, noise in ((0.5, 200, 'direction'), (0.3, 67, 'direction'), (1.0, 3000, 'direction'), (0.5, 0, 'direction'),
                         (0.5, 200, 'walk'), (0.5, 200, 'replot'), (0.0, 100, 'direction')):
        st.update(coherence=c, lifetime_ms=ms, noise=noise)
        N, step, n = S.rdk_lifetime_updates(st), st['speed_cm_s'] / hz, st['n_dots']
        prev = S.rdk_state(st, 49.5 / hz)
        reborn = 0
        for k in range(50, 120):
            cur = S.rdk_state(st, (k + 0.5) / hz)
            pos0, age0, sig0, dir0 = prev
            pos1, age1, sig1, dir1 = cur
            assert sig1.sum() == round(c * n), (c, sig1.sum())
            live = age1 == age0 + 1
            new = ~live
            assert np.all(age1[new] == 0) and np.all(sig1[live] == sig0[live]) and np.all(dir1[live] == dir0[live])
            if N > 0:
                assert np.all(age1 < N) and np.all(new == (age0 == N - 1)), 'lifetime'
            else:
                assert not new.any()
            reborn += new.sum()
            d = disp(st, pos0, pos1)
            s, z = live & sig1, live & ~sig1
            assert np.allclose(d[s], [step, 0], atol=1e-9), 'signal step'
            if noise == 'direction':
                assert np.allclose(d[z], step * np.column_stack([np.cos(dir1[z]), np.sin(dir1[z])]), atol=1e-9)
            elif noise == 'walk':
                assert np.allclose(np.hypot(*d[z].T), step, atol=1e-9)
            prev = cur
        print('coherence %.1f, lifetime %4g ms (%s), noise %-9s: signal dots exactly %d of %d at every update; '
              'roles fixed per life; %.1f dots reborn per update (expected %.1f)'
              % (c, ms, '%d updates' % N if N else 'no limit', noise, round(c * n), n, reborn / 70.0, n / N if N else 0))
    # random access = sequential
    st.update(coherence=0.6, lifetime_ms=100, noise='walk')
    seq = [S.rdk_dots(st, (k + 0.5) / hz) for k in range(0, 700)]
    S._RDK_CACHE.clear()
    for k in (650, 3, 400, 256, 699, 0, 512):
        assert np.array_equal(S.rdk_dots(st, (k + 0.5) / hz), seq[k]), k
    print('random access (fresh cache, any order) = sequential frames')
    # mask vs brute force, small field with wrap-around
    st = S.new_stimulus('rdk', frame='arena')
    st.update(n_dots=60, major_cm=1.0, minor_cm=0.6, diameter_cm=0.08)
    u = np.linspace(-0.6, 0.6, 401); l1, l2 = np.meshgrid(u, u)
    m = S.rdk_mask(st, 0.37, l1, l2)
    D = S.rdk_dots(st, 0.37)
    W, H = st['major_cm'], st['minor_cm']
    dx = np.mod(l1[..., None] - D[:, 0] + W / 2, W) - W / 2
    dy = np.mod(l2[..., None] - D[:, 1] + H / 2, H) - H / 2
    ref = (np.hypot(dx, dy).min(-1) <= 0.04) & (np.abs(l1) <= W / 2) & (np.abs(l2) <= H / 2)
    assert np.array_equal(m, ref), int(np.sum(m != ref))
    print('mask = brute force on %d pixels (%d dot pixels)' % (m.size, m.sum()))
    # render time; and the time to reach a late frame from scratch
    sc = S.default_scene()
    sc['stimuli'].append(S.new_stimulus('rdk', frame='arena', name='dots'))
    R = Renderer()
    R.render(sc, 0.0)
    t0 = time.time()
    for k in range(10):
        fr = R.render(sc, 0.1 + k / 30)
    print('bottom rig, 1000 dots, %d px discs: %.3f s per frame; areas %s'
          % (sc['view']['pixels'], (time.time() - t0) / 10, {k: round(v) for k, v in fr['area'].items()}))
    S._RDK_CACHE.clear()
    t0 = time.time(); S.rdk_dots(sc['stimuli'][0], 600.0)
    print('first frame at t = 10 min from scratch: %.2f s (then cached)' % (time.time() - t0))
    # bowl: every dot is an exact disc on the sphere = the same retinal image as a bowl "dot" stimulus there
    for seed in (1, 2, 3, 5):
        sc = S.load_scene(os.path.join(HERE, '..', 'examples', 'bowl_head_fixed.json')); sc['stimuli'] = []
        st = S.new_stimulus('rdk', frame='bowl', name='dots')
        st.update(geometry='sheet', n_dots=1, diameter_cm=0.5, speed_cm_s=0.0, coherence=1.0, lifetime_ms=0, seed=seed)
        Ro = sc['rig']['bowl_outer_diameter_cm'] / 2
        P = S.placement_bowl(st, 0.0, Ro); D = S.rdk_dots(st, 0.0)[0]; rho = np.hypot(*D)
        U = np.cos(rho / Ro) * P['C'] + np.sin(rho / Ro) * (D[0] * P['e1'] + D[1] * P['e2']) / rho
        dot = S.new_stimulus('dot', frame='bowl', name='dots'); dot['diameter_cm'] = 0.5
        dot['path'] = [{'t': 0.0, 'bowl_az_deg': float(np.degrees(np.arctan2(U[1], U[0]))), 'height_cm': float(Ro + Ro * U[2]),
                        'angle_deg': 0.0}]
        R = Renderer()
        sc['stimuli'] = [st]; a = R.render(sc, 0.0)
        sc['stimuli'] = [dot]; b = R.render(sc, 0.0)
        assert a['area'] == b['area'] and all(np.array_equal(a[k], b[k], equal_nan=True) for k in 'LR'), (seed, a['area'], b['area'])
    print('bowl: moving dots are exact discs on the sphere (identical to bowl dot stimuli, 4 positions)')
    check_drum_dots()
    print('rdk test passed')


def check_drum_dots():
    """Dots around the fish (bowl default): signal dots rotate around the axis, dots spread evenly over all
    directions, and each rendered dot covers exactly the view directions within diameter_deg / 2 of its centre
    (seen from the head)."""
    from retina_app.render import drum_centre
    from retina_app.rigs import make_rig
    sc = S.load_scene(os.path.join(HERE, '..', 'examples', 'bowl_head_fixed.json'))
    for ax in ('yaw', 'pitch', 'roll'):
        st = S.new_stimulus('rdk', frame='bowl', name='dots'); st.update(axis=ax, coherence=1.0, lifetime_ms=0, speed_deg_s=30.0)
        assert S.is_drum(st)
        C, h = drum_centre(sc, make_rig(sc['rig']))
        U0, U1 = S.drum_dot_dirs(st, h, 0.0), S.drum_dot_dirs(st, h, 1 / 30)
        d = (S.drum_angle_deg(st, U1, h) - S.drum_angle_deg(st, U0, h) + 180) % 360 - 180
        _, _, a = S.drum_frame(st, h)
        assert np.allclose(d, 1.0) and np.allclose(U0 @ a, U1 @ a), ax          # 30 deg/s / 30 Hz around the axis
        z = U0 @ a
        assert abs(z.mean()) < 0.05 and abs((z ** 2).mean() - 1 / 3) < 0.03, ax   # uniform over the sphere
        sc['stimuli'] = [st]; R = Renderer(ss=1); fr = R.render(sc, 0.2)
        for side in 'LR':
            H, _ = R._traced[side]; ok = H['ok']
            V = H['bowl'][ok] - C; V = V / np.linalg.norm(V, axis=1, keepdims=True)
            U = S.drum_dot_dirs(st, h, 0.2)
            ang = np.degrees(np.arccos(np.clip((V @ U.T).max(1), -1, 1)))
            want = ang <= st['diameter_deg'] / 2
            assert np.array_equal(want, fr[side][ok] == 0.0), (ax, side)
    print('dots around the fish: rotate around yaw / pitch / roll, spread evenly, exact discs of diameter_deg')


if __name__ == '__main__':
    main()
