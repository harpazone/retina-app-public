"""Awkward input files and failed file actions.

1. Scene files are UTF-8 on every OS (names and movie paths with non-ASCII characters survive save + load);
   broken scenes give clear messages; a scene whose camera movie is missing is drawn and exported without it.
2. Fish CSV: rows with NaN (tracking gaps) are dropped, as for .mat files, so every frame still renders; Excel's
   UTF-8 byte-order mark is skipped; text fish ids give a clear error.
3. .mat headings in "auto" units are read as degrees or radians once for the whole file, not per fish.
4. GUI (offscreen): opening a broken scene, saving or exporting to a folder that does not exist show a warning and
   keep the open scene instead of ending the app.
Usage: python tests/validate_inputs.py"""
import os, sys, tempfile
import numpy as np
import scipy.io as sio
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from retina_app import scene as S
from retina_app.render import Renderer

D = tempfile.mkdtemp(prefix='retina_app_inputs_')


def write(name, txt):
    p = os.path.join(D, name)
    with open(p, 'w', encoding='utf-8', newline='') as f:
        f.write(txt)
    return p


# 1. UTF-8 scenes
sc = S.default_scene(); sc['name'] = 'Fisch \u00fc \u00b5m'
S.save_scene(sc, os.path.join(D, 'u.json'))
assert S.load_scene(os.path.join(D, 'u.json'))['name'] == sc['name']
p = write('u8.json', '{"name": "\u00fc \u03bc", "video": {"path": "Fische/\u00fc.mp4"}}')
sc = S.load_scene(p)
assert sc['name'] == '\u00fc \u03bc' and sc['video']['path'].endswith('Fische/\u00fc.mp4'), (sc['name'], sc['video']['path'])
print('scenes: non-ASCII names and movie paths survive save / load')
for txt, msg in [('[]', 'JSON object'), ('{"rig": null}', "'rig'"), ('{"stimuli": 5}', 'stimuli'), ('{"fps": 0}', 'fps'),
                 ('{"stimuli": [{"name": "e", "shape": "ellipse", "path": []}]}', 'no path')]:
    try:
        S.load_scene(write('broken.json', txt)); raise AssertionError('accepted ' + txt)
    except ValueError as e:
        assert msg in str(e), (txt, str(e))
print('scenes: broken files give clear messages')
# a scene shared without its camera movie is drawn without it
import json, shutil
src = os.path.join(HERE, '..', 'example_data', 'group_21dpf', 'dish_5fish_21dpf.json')
shutil.copy(src, D)
sc = S.load_scene(os.path.join(D, 'dish_5fish_21dpf.json'))
assert sc['video']['path'] and not os.path.isfile(sc['video']['path'])
sc['duration_s'] = 0.2; sc['view']['export_pixels'] = 121
from retina_app.render import export_pdf, export_mp4
export_pdf(sc, 0.1, os.path.join(D, 'nomovie.pdf')); export_mp4(sc, os.path.join(D, 'nomovie.mp4'), workers=1)
assert os.path.getsize(os.path.join(D, 'nomovie.pdf')) > 0 and os.path.getsize(os.path.join(D, 'nomovie.mp4')) > 0
print('dish scene without its movie: PDF and MP4 export without it')

# 2. fish CSV
hdr = 't,fish,x_cm,y_cm,heading_deg\n'
p = write('gap.csv', hdr + '0,1,0,0,0\n0.1,1,nan,nan,nan\n0.2,1,0.2,0,0\n0,2,1,1,90\n0.1,2,1,1,90\n0.2,2,1,1,90\n')
F = S.read_fish_csv(p)
assert F[1]['t'] == [0.0, 0.2] and len(F[2]['t']) == 3, F
sc = S.default_scene(); S.import_fish_csv(sc, p, observer=2)
fr = Renderer().render(sc, 0.1)                                   # in the gap: fish 1 interpolated, no error
assert not any(np.isnan(v) for st in sc['stimuli'] for k in st['path'] for v in k.values()), 'NaN left in a path'
p = write('bom.csv', '\ufeff' + hdr + '0,1,0,0,0\n1,1,1,1,1\n')
assert list(S.read_fish_csv(p)) == [1]
p = write('ids.csv', hdr + '0,A,0,0,0\n1,A,1,1,1\n')
try:
    S.read_fish_csv(p); raise AssertionError('text fish ids accepted')
except ValueError as e:
    assert 'numbers' in str(e)
tr = S.load_trajectory_csv(write('traj.csv', 't,x_cm,y_cm,heading_deg\n0,0,0,0\n0.1,nan,0,0\n0.2,1,0,0\n'))
assert tr['t'] == [0.0, 0.2], tr
print('fish CSV: NaN rows dropped and rendered, byte-order mark skipped, text ids refused')

# 3. heading units decided once per file
rng = np.random.default_rng(0); n = 50
H = np.vstack([rng.uniform(-180, 180, n), rng.uniform(1, 5, n)])            # fish 2 only turns a few degrees
sio.savemat(os.path.join(D, 'deg.mat'), {'x': np.zeros((2, n)), 'y': np.zeros((2, n)), 'h': H, 'fps': 30.0})
F = S.read_fish_mat(os.path.join(D, 'deg.mat'), 'x', 'y', 'h', convention='east_ccw')
assert np.allclose(F[2]['heading_deg'], H[1]), (min(F[2]['heading_deg']), max(F[2]['heading_deg']))
sio.savemat(os.path.join(D, 'rad.mat'), {'x': np.zeros((2, n)), 'y': np.zeros((2, n)), 'h': np.radians(H), 'fps': 30.0})
F = S.read_fish_mat(os.path.join(D, 'rad.mat'), 'x', 'y', 'h', convention='east_ccw')
assert np.allclose(np.mod(F[1]['heading_deg'], 360), np.mod(H[0], 360))
try:
    S.read_fish_mat(os.path.join(D, 'deg.mat'), 'x', 'y', 'h', fps=0); raise AssertionError('fps 0 accepted')
except ValueError:
    pass
print('.mat headings: degrees / radians decided for the whole file')

# 4. GUI: failed file actions warn instead of ending the app
from PyQt5 import QtWidgets
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
from retina_app import gui
warnings = []
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: warnings.append(a[1]))
w = gui.Main(os.path.join(HERE, '..', 'examples', 'flat_screen.json')); app.processEvents()
name = w.sc['name']
missing = os.path.join(D, 'no', 'such', 'folder')
for bad in (write('empty.json', ''), write('list.json', '[]'), write('rignull.json', '{"rig": null}')):
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (bad, ''))
    w.open()
    assert w.sc['name'] == name, 'open scene replaced by a broken file'
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (os.path.join(missing, 'x.json'), ''))
w.save_as(); assert w.path != os.path.join(missing, 'x.json')
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (os.path.join(missing, 'x.pdf'), ''))
w.export_pdf()
assert warnings == ['Open scene'] * 3 + ['Save scene', 'Export frame'], warnings
gui.install_error_dialog(); sys.excepthook(ValueError, ValueError('test'), None)
assert warnings[-1] == 'retina_app'
w2 = gui.Main(os.path.join(D, 'dish_5fish_21dpf.json')); w2.redraw()
assert w2.statusBar().currentMessage().startswith('camera movie not found'), w2.statusBar().currentMessage()
print('GUI: broken scene, failed save and failed PDF export warn and keep the scene')
print('input test passed')
