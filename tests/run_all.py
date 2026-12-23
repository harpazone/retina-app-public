"""Run every self-contained test (no external data needed) and report pass / fail.
Usage: python tests/run_all.py            (GUI tests run off screen)"""
import os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = ['validate_against_model.py', 'validate_bowl.py', 'validate_walls.py', 'validate_rdk.py', 'validate_stimlog.py',
         'validate_dish_video.py', 'validate_inputs.py', 'validate_example_data.py', 'smoke_gui.py', 'export_gui_parallel.py']


def main():
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', PYTHONWARNINGS='ignore')
    out = tempfile.mkdtemp(prefix='retina_app_tests_')
    res = []
    for t in TESTS:
        args = [sys.executable, os.path.join(HERE, t)] + ([out] if t in ('export_gui_parallel.py', 'validate_example_data.py') else [])
        t0 = time.time()
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, universal_newlines=True)
        ok = p.returncode == 0
        last = [l for l in p.stdout.splitlines() if l.strip() and 'propagateSize' not in l]
        res.append((t, ok, time.time() - t0))
        print('%-28s %s  %5.0f s   %s' % (t, 'PASS' if ok else 'FAIL', time.time() - t0, last[-1][:80] if last else ''))
        if not ok:
            print('\n'.join('    ' + l for l in last[-15:]))
    nfail = sum(not ok for _, ok, _ in res)
    print('%d of %d tests passed' % (len(res) - nfail, len(res)))
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
