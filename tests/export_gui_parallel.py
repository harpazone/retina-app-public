"""GUI export test (offscreen): add a grating on each rig, then export a 2 s MP4 through the GUI's own export
(parallel workers) and compare its speed with a one-process export.
Usage: set QT_QPA_PLATFORM=offscreen and run python tests/export_gui_parallel.py <out folder>"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication(sys.argv)
    from retina_app.gui import Main
    from retina_app import render
    w = Main(); w.show(); app.processEvents()
    for rig in ('bottom', 'cylinder', 'screen', 'bowl'):
        w.w_rig.setCurrentIndex(w.w_rig.findData(rig)); w.change_rig(); app.processEvents()
        w.add_stim('grating'); app.processEvents()
        st = w.sc['stimuli'][-1]
        assert st['shape'] == 'grating' and not w.f_speed.isHidden() and not w.f_width.isHidden()
        w.q_width.setValue(0.4); w.q_speed.setValue(0.8); app.processEvents()
        if st.get('geometry') == 'drum':                   # bowl: bars around the fish, deg and deg/s
            assert abs(st['period_deg'] - 0.8) < 1e-9 and st['speed_deg_s'] == 0.8
            w.q_width.setValue(15); w.q_speed.setValue(30); app.processEvents()
        else:
            assert st['period_cm'] == 0.8 and st['speed_cm_s'] == 0.8
        w.redraw()
        fr = w.renderer.render(w.sc, 0.5)
        dark = sum(int((fr[s] == 0).sum()) for s in 'LR')
        print('%-8s grating: %d dark pixels at t = 0.5 s, status "%s"' % (rig, dark, w.statusBar().currentMessage()[:50]))
        assert dark > 0
    # export the cylinder grating through the GUI (file dialog answered automatically)
    w.w_rig.setCurrentIndex(w.w_rig.findData('cylinder')); w.change_rig(); app.processEvents()
    w.sc['duration_s'] = 2.0; w.load_into_widgets(); app.processEvents()
    p = os.path.join(out, 'gui_export_cylinder_grating.mp4')
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (p, ''))
    t0 = time.time(); w.export_mp4(); tp = time.time() - t0
    t0 = time.time(); render.export_mp4(w.sc, p.replace('.mp4', '_1proc.mp4'), workers=1); t1 = time.time() - t0
    import imageio
    n = imageio.get_reader(p).count_frames()
    print('GUI export: %d frames in %.0f s (parallel) vs %.0f s (one process)' % (n, tp, t1))
    assert n == len(render.frame_times(render.hires(w.sc)))
    print('export test passed')


if __name__ == '__main__':
    main()
