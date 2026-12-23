"""GUI smoke test (offscreen): load scenes, switch rigs, add stimuli, convert frames, render; saves a screenshot.
Usage: set QT_QPA_PLATFORM=offscreen and run python tests/smoke_gui.py [screenshot.png]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from PyQt5 import QtWidgets
app = QtWidgets.QApplication(sys.argv)
from retina_app.gui import Main

w = Main(os.path.join(HERE, '..', 'examples', 'bowl_head_fixed.json')); w.show(); app.processEvents()
assert w.statusBar().currentMessage() == '', w.statusBar().currentMessage()
w.add_stim('ellipse'); app.processEvents()
assert w.sc['stimuli'][-1]['frame'] == 'bowl'
w.w_slider.setValue(60); app.processEvents()
# switch to bottom: bowl stimuli are listed as not shown
w.w_rig.setCurrentIndex(w.w_rig.findData('bottom')); w.change_rig(); app.processEvents(); w.redraw()
print('bottom rig status:', w.statusBar().currentMessage()[:80])
assert w.sc['fish']['eye']['eye_height_cm'] == 0.3 and w.sc['view']['topview_halfwidth_cm'] == 1.5
w.add_stim('dot'); app.processEvents()
assert w.sc['stimuli'][-1]['frame'] == 'fish'
w.e_frame.setCurrentText('arena'); w.change_frame(); w.e_frame.setCurrentText('fish'); w.change_frame()
print('fish->arena->fish:', w.sc['stimuli'][-1]['path'])
w.w_rig.setCurrentIndex(w.w_rig.findData('bowl')); w.change_rig(); app.processEvents(); w.redraw()
w.w_refr.setChecked(False); app.processEvents(); w.redraw()
print('bowl rig, refraction off, status:', w.statusBar().currentMessage()[:80])
# fish: add one, import the three-fish CSV, check long-path handling
w.w_rig.setCurrentIndex(w.w_rig.findData('bottom')); w.change_rig(); app.processEvents()
w.add_stim('fish'); app.processEvents(); w.redraw()
assert w.sc['stimuli'][-1]['shape'] == 'fish' and w.e_anchor.isVisible() is not None
from retina_app import scene as S
S.import_fish_csv(w.sc, os.path.join(HERE, '..', 'examples', 'three_fish.csv'), observer=1); w.load_into_widgets(); app.processEvents()
w.w_list.setCurrentRow(len(w.sc['stimuli']) - 1); app.processEvents()
assert w.e_tab.rowCount() == 200 and 'read only' in w.e_tabnote.text(), w.e_tabnote.text()
w.w_slider.setValue(120); app.processEvents(); w.redraw()
print('fish import: %d stimuli, observer trajectory %d samples' % (len(w.sc['stimuli']), len(w.sc['fish']['trajectory']['t'])))
# .mat import through the dialog: rows = fish, heading from north clockwise, fish 2 = observer, width 0.12 cm
from retina_app.gui import ImportFishDialog
n0 = len(w.sc['stimuli'])
dlg = ImportFishDialog(w, os.path.join(HERE, '..', 'examples', 'three_fish_tracks.mat'))
assert [dlg.v[k].currentData() for k in sorted(dlg.v)][:1] and dlg.obs.count() == 4, dlg.obs.count()
assert dlg.file_fps == 30 and dlg.fps.value() == 30 and abs(dlg.anchor.value() - S.FISH_CENTROID) < 1e-9
dlg.obs.setCurrentIndex(1); dlg.W.setValue(0.12)
S.import_fish_tracks(w.sc, dlg.tracks(), observer=dlg.observer(), **dlg.body()); w.load_into_widgets(); app.processEvents()
assert len(w.sc['stimuli']) == n0 + 2 and len(w.sc['fish']['trajectory']['t']) == 286
w.w_list.setCurrentRow(len(w.sc['stimuli']) - 1); app.processEvents()
assert w.l_minor.text() == 'max body width (cm)' and abs(w.e_minor.value() - 0.12) < 1e-9
w.e_minor.setValue(0.15); app.processEvents(); assert abs(w.sc['stimuli'][-1]['body_width_cm'] - 0.15) < 1e-9
w.redraw(); print('mat import: observer = fish 2 (286 samples after the NaN gap), body width editable')
# wall rigs: cylinder and flat screen
w.w_rig.setCurrentIndex(w.w_rig.findData('cylinder')); w.change_rig(); app.processEvents()
assert not w.w_cyl_r.isHidden() and not w.w_refr.isHidden() and w.w_bowl_d.isHidden() and w.w_scr_d.isHidden()
w.add_stim('ellipse'); app.processEvents(); w.redraw()
assert w.sc['stimuli'][-1]['frame'] == 'cylinder' and w.sc['view']['topview_halfwidth_cm'] == 2.4
w.w_cyl_r.setValue(2.5); app.processEvents(); assert w.sc['rig']['cyl_inner_radius_cm'] == 2.5
w.w_rig.setCurrentIndex(w.w_rig.findData('screen')); w.change_rig(); app.processEvents()
assert not w.w_scr_d.isHidden() and not w.w_refr.isHidden() and w.w_cyl_r.isHidden()
w.add_stim('dot'); w.w_scr_d.setValue(3.0); app.processEvents(); w.redraw()
assert w.sc['stimuli'][-1]['frame'] == 'screen' and w.sc['rig']['screen_distance_cm'] == 3.0
print('wall rigs: cylinder + flat screen controls and stimuli ok, status:', w.statusBar().currentMessage()[:60])
# top bar: object type, simple motions, grating width, moving dots
w.w_rig.setCurrentIndex(w.w_rig.findData('bottom')); w.change_rig(); app.processEvents()
w.add_stim('dot'); app.processEvents(); st = w.sc['stimuli'][-1]
assert not w.f_size.isHidden() and w.f_shape.isHidden() and st['motion']['type'] == 'none'
w.q_size.setValue(0.3); assert st['diameter_cm'] == 0.3 and '\u00b0' in w.f_size.suf.text()
w.q_type.setCurrentText('ellipse'); w.change_type(); app.processEvents()
assert st['shape'] == 'ellipse' and not w.f_shape.isHidden() and st['name'].startswith('ellipse')
w.s_w.setValue(0.4); assert st['major_cm'] == 0.4
w.q_motion.setCurrentIndex(w.q_motion.findData('sweep')); w.read_quick(); app.processEvents()
assert st['motion']['type'] == 'sweep' and len(st['path']) == 2 and not w.f_end.isHidden()
w.q_end.setValue(-120.0); w.q_mdur.setValue(3.0); app.processEvents()
assert st['path'][-1]['azimuth_deg'] == -120.0 and abs(st['path'][-1]['t'] - 3.0) < 1e-9, st['path']
w.q_motion.setCurrentIndex(w.q_motion.findData('line')); w.read_quick(); app.processEvents()
assert len(st['path']) > 10 and not w.f_mdir.isHidden()
w.e_tab.item(0, 1).setText('-50'); app.processEvents()
assert st['motion']['type'] == 'custom' and w.f_p1.isHidden()
w.redraw(); print('object: dot -> ellipse, sweep, line, keyframes ok, status:', w.statusBar().currentMessage()[:60])
w.add_stim('grating'); app.processEvents(); g = w.sc['stimuli'][-1]
w.q_width.setValue(0.25); assert abs(g['period_cm'] - 0.5) < 1e-9
w.g_light.setValue(0.75); app.processEvents(); assert abs(g['period_cm'] - 1.0) < 1e-9 and abs(g['duty'] - 0.25) < 1e-9
assert w.f_width.lab.text() == 'dark stripe width'
w.q_dir.setValue(-90); assert abs(S.motion_direction(g) + 90) < 1e-9
w.add_stim('rdk'); app.processEvents(); r = w.sc['stimuli'][-1]
w.q_coh.setValue(0.9); w.q_life.setValue(200); app.processEvents()
assert r['coherence'] == 0.9 and r['lifetime_ms'] == 200 and 'makes 5 jumps' in w.q_rnote.text(), w.q_rnote.text()
w.r_n.setValue(200); assert r['n_dots'] == 200
assert r['noise'] == 'direction'
w.q_noise.setCurrentIndex(w.q_noise.findData('walk')); w.read_quick(); assert r['noise'] == 'walk'
w.redraw(); print('grating + moving dots top bar ok:', w.q_rnote.text())
# rig switch: stimuli move to the new rig and come back unchanged
w.w_rig.setCurrentIndex(w.w_rig.findData('bottom')); w.change_rig(); app.processEvents()
w.sc['stimuli'] = []; w.load_into_widgets()
w.add_stim('rdk'); w.q_coh.setValue(0.8); w.q_dir.setValue(90); w.add_stim('grating'); w.add_stim('dot'); w.q_size.setValue(0.3)
app.processEvents()
before = [dict((k, v) for k, v in s.items() if k != '_by_rig') for s in w.sc['stimuli']]
for rig in ('cylinder', 'bowl', 'screen'):
    w.w_rig.setCurrentIndex(w.w_rig.findData(rig)); w.change_rig(); app.processEvents(); w.redraw()
    assert [s['frame'] for s in w.sc['stimuli']] == [rig] * 3, [s['frame'] for s in w.sc['stimuli']]
    assert not w.statusBar().currentMessage().startswith('not shown'), w.statusBar().currentMessage()
    r = w.sc['stimuli'][0]
    hd = S.fish_pose(w.sc, 0.0)[2]
    assert r['coherence'] == 0.8 and abs((S.direction_to_fish(r, hd) - 90 + 180) % 360 - 180) < 1e-9, (rig, S.motion_direction(r), hd)
    assert w.sc['stimuli'][2]['diameter_cm'] == 0.3
w.w_rig.setCurrentIndex(w.w_rig.findData('bottom')); w.change_rig(); app.processEvents()
after = [dict((k, v) for k, v in s.items() if k != '_by_rig') for s in w.sc['stimuli']]
assert after == before
print('rig switch: stimuli moved to cylinder / bowl / screen (direction and settings kept), restored on bottom')
# bowl gratings: bars around the fish (default) and flat sheet
w.w_rig.setCurrentIndex(w.w_rig.findData('bowl')); w.change_rig(); app.processEvents()
w.add_stim('grating'); app.processEvents(); g = w.cur()
assert S.is_drum(g) and w.f_axis.isVisibleTo(w) and not w.f_dir.isVisibleTo(w)
w.q_axis.setCurrentIndex(w.q_axis.findData('pitch')); w.read_quick(); assert g['axis'] == 'pitch'
w.q_width.setValue(20); assert abs(g['period_deg'] - 40) < 1e-9
w.q_speed.setValue(-45); assert g['speed_deg_s'] == -45
w.redraw()
w.q_geom.setCurrentIndex(w.q_geom.findData('sheet')); w.change_geometry(); app.processEvents()
assert not S.is_drum(g) and w.f_dir.isVisibleTo(w) and not w.f_axis.isVisibleTo(w)
w.redraw()
w.q_geom.setCurrentIndex(w.q_geom.findData('drum')); w.change_geometry(); assert g['axis'] == 'pitch' and S.is_drum(g)
w.add_stim('rdk'); app.processEvents(); d = w.cur()
assert S.is_drum(d) and w.f_axis.isVisibleTo(w) and w.f_coh.isVisibleTo(w) and not w.f_dir.isVisibleTo(w)
assert w.f_geom.lab.text() == 'dots'
w.q_coh.setValue(0.7); w.q_speed.setValue(20); w.q_axis.setCurrentIndex(w.q_axis.findData('roll')); w.read_quick()
assert d['coherence'] == 0.7 and d['speed_deg_s'] == 20 and d['axis'] == 'roll'
w.r_d.setValue(4.0); assert d['diameter_deg'] == 4.0
w.redraw()
w.q_geom.setCurrentIndex(w.q_geom.findData('sheet')); w.change_geometry(); assert not S.is_drum(d) and w.f_dir.isVisibleTo(w)
w.redraw()
print('bowl bars and dots around the fish ok')
if len(sys.argv) > 1:
    w.resize(1500, 900); app.processEvents(); w.grab().save(sys.argv[1])
print('GUI smoke test passed')
