"""PyQt5 GUI: edit a scene (rig, fish, stimuli), scrub / play the retinal view, export MP4 or a PDF frame.
Run: retina-app [scene.json]   (or python -m retina_app [scene.json])

Layout: a top bar with the few controls a user changes often (rig, fish age, view, the
selected stimulus' essential settings), the picture, and play / time under it. Everything else sits in drop-down
dialogs: "more" for the selected stimulus, "Advanced" for rig geometry, eyes, fish position, camera video and view."""
import copy, os, sys, time
import numpy as np
from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from .eyes import AGE_PRESETS, EYE_KEYS
from .rigs import RIG_TYPES, RIG_FRAMES
from . import scene as S
from .render import Renderer, FrameFigure, export_mp4, export_pdf, frame_times
from . import video as V

EYE_LABELS = {'eye_radius_um': ('eye radius (um)', 50, 2000, 1), 'eye_height_cm': ('eye height above screen / floor (cm)', 0.01, 50, 3),
              'eye_separation_cm': ('eye separation (cm)', 0, 1, 3), 'eye_axis_forward_deg': ('eye axis forward of lateral (deg)', -30, 90, 1),
              'eye_field_deg': ('field of each eye (deg)', 30, 200, 1)}
PATH_LABELS = {'t': 't (s)', 'azimuth_deg': 'azimuth (deg, + right)', 'distance_cm': 'distance (cm)',
               'orientation_deg': 'orientation (deg, 0 radial)', 'x_cm': 'x (cm)', 'y_cm': 'y (cm)', 'angle_deg': 'angle (deg)',
               'bowl_az_deg': 'around bowl (deg, ccw from +x)', 'height_cm': 'height above bottom / floor (cm)',
               'cyl_az_deg': 'around cylinder (deg, ccw from +x)', 'screen_x_cm': 'along screen (cm, + right)'}
MAX_TABLE_ROWS = 200          # longer paths (trajectories) are shown read-only
RIG_VIEW = {'bottom': dict(topview_halfwidth_cm=1.5, eye_height_cm=0.3), 'bowl': dict(topview_halfwidth_cm=3.2, eye_height_cm=0.4),
            'cylinder': dict(topview_halfwidth_cm=2.4, eye_height_cm=5.0), 'screen': dict(topview_halfwidth_cm=2.6, eye_height_cm=5.0),
            'dish': dict(topview_halfwidth_cm=3.0, eye_height_cm=0.6)}
# wall rigs: the fish sits at mid height of the 10 cm wall / screen, so the screen fills its view equally above and below
OBJECTS = ('dot', 'ellipse', 'bar')
ADD_TYPES = [('Object (dot / ellipse / bar)', 'dot'), ('Grating (moving bars)', 'grating'),
             ('Moving dots (random-dot kinematogram)', 'rdk'), ('Fish', 'fish')]
# "where" fields of a single object, per frame: (first, second, sweep-end label)
WHERE = {'fish': (('azimuth', 'deg, + right'), ('distance', 'cm'), 'to (deg)'),
         'arena': (('x', 'cm'), ('y', 'cm'), 'to x (cm)'),
         'bowl': (('around', 'deg'), ('height', 'cm'), 'to (deg)'),
         'cylinder': (('around', 'deg'), ('height', 'cm'), 'to (deg)'),
         'screen': (('along screen', 'cm, + right'), ('height', 'cm'), 'to (cm)')}
DIR_HELP = {'fish': '0 forward, 90 right', 'arena': 'ccw from arena +x',
            'bowl': '0 left to right, 90 up the wall ahead of the fish at the start'}   # walls: 0 right, 90 up
MOTION_ITEMS = [('still', 'none'), ('sweep', 'sweep'), ('straight line', 'line'), ('keyframes (edit under more)', 'custom')]


def dspin(lo, hi, dec, val, step=None):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi); w.setDecimals(dec); w.setValue(val)
    w.setSingleStep(step or 10 ** (-dec + 1) if dec > 1 else 1)
    w.setKeyboardTracking(False)
    return w


def fmt_on(on):
    return '; '.join('%g-%g' % (a, b) for a, b in on)


def parse_on(txt):
    out = []
    for part in txt.replace(',', ';').split(';'):
        part = part.strip()
        if part:
            a, b = part.split('-')
            out.append([float(a), float(b)])
    return out


class StimCombo(QtWidgets.QComboBox):
    """Stimulus picker: a combo box with the few list-widget calls the window uses."""

    class _Item:
        def __init__(self, box, i):
            self.box, self.i = box, i

        def setText(self, s):
            self.box.setItemText(self.i, s)

    def currentRow(self):
        return self.currentIndex()

    def setCurrentRow(self, i):
        self.setCurrentIndex(i)

    def takeItem(self, i):
        self.removeItem(i)

    def currentItem(self):
        return self._Item(self, self.currentIndex())


class Main(QtWidgets.QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.sc, self.path = (S.load_scene(path), path) if path else (S.default_scene(), None)
        self.renderer, self.play_renderer, self.t, self._busy = Renderer(), Renderer(ss=1, dish_pieces=8), 0.0, False
        self.redraw_timer = QtCore.QTimer(self, singleShot=True, interval=60, timeout=self.redraw)
        self.play_timer = QtCore.QTimer(self, timeout=self.step)
        self._build()
        self.load_into_widgets()

    # ------------------------------------------------------------------ layout
    def _dialog(self, title, *widgets):
        d = QtWidgets.QDialog(self, QtCore.Qt.Tool)
        d.setWindowTitle(title)
        lay = QtWidgets.QVBoxLayout(d)
        for w in widgets:
            lay.addWidget(w)
        return d

    def _show(self, d, anchor=None):
        if anchor is not None and not d.isVisible():
            d.adjustSize()
            d.move(anchor.mapToGlobal(QtCore.QPoint(0, anchor.height())))
        d.show(); d.raise_(); d.activateWindow()

    def _field(self, lay, label, w, suffix=None):
        """label + widget (+ unit text) as one item of a top-bar row, so it can be shown / hidden as a unit."""
        box = QtWidgets.QWidget(); h = QtWidgets.QHBoxLayout(box)
        h.setContentsMargins(0, 0, 10, 0); h.setSpacing(4)
        lab = QtWidgets.QLabel(label); h.addWidget(lab); h.addWidget(w)
        suf = None
        if suffix is not None:
            suf = QtWidgets.QLabel(suffix); suf.setStyleSheet('color:#555'); h.addWidget(suf)
        box.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        lay.addWidget(box)
        box.lab, box.suf = lab, suf
        return box

    def _build(self):
        self.resize(1500, 900)
        fileM = self.menuBar().addMenu('&File')
        for name, fn, key in [('New', self.new, 'Ctrl+N'), ('Open...', self.open, 'Ctrl+O'), ('Save', self.save, 'Ctrl+S'),
                              ('Save as...', self.save_as, None), (None, None, None),
                              ('Import fish trajectories...', self.import_fish, 'Ctrl+I'),
                              ('Open stimulus log (CSV)...', self.open_stimlog, 'Ctrl+L'), (None, None, None),
                              ('Export MP4...', self.export_mp4, 'Ctrl+E'),
                              ('Export frame as PDF...', self.export_pdf, None)]:
            if name is None:
                fileM.addSeparator(); continue
            act = fileM.addAction(name, fn)
            if key: act.setShortcut(key)

        # ============================================================ advanced dialogs (built from group boxes)
        # scene
        g = QtWidgets.QGroupBox('Scene'); f = QtWidgets.QFormLayout(g)
        self.w_name = QtWidgets.QLineEdit(); self.w_name.editingFinished.connect(self.read_scene)
        self.w_fps = QtWidgets.QSpinBox(); self.w_fps.setRange(1, 240); self.w_fps.valueChanged.connect(self.read_scene)
        f.addRow('name', self.w_name); f.addRow('video frames per second', self.w_fps)
        self.d_scene = self._dialog('Scene', g)
        # rig
        self.w_rig = QtWidgets.QComboBox()
        for k, v in RIG_TYPES.items():
            self.w_rig.addItem(v, k)
        self.w_rig.activated.connect(self.change_rig)
        g = QtWidgets.QGroupBox('Rig geometry'); f = QtWidgets.QFormLayout(g)
        self.w_bg = dspin(0, 1, 2, 1, 0.1); self.w_bg.valueChanged.connect(self.read_scene)
        f.addRow('background (0 black - 1 white)', self.w_bg)
        self.rig_rows = {}                                    # rig type -> [(label, widget)] shown only for that rig
        self.w_arena = dspin(0.5, 100, 2, 9.5)
        self.w_bowl_d = dspin(0.5, 100, 2, 5.9); self.w_bowl_w = dspin(0, 2, 3, 0.1, 0.01)
        self.w_refr = QtWidgets.QCheckBox('refraction (water / acrylic)')
        self.w_nwall = dspin(1, 3, 3, 1.49, 0.01); self.w_nwater = dspin(1, 3, 3, 1.333, 0.01)
        self.w_cyl_r = dspin(0.2, 100, 2, 2.0); self.w_cyl_w = dspin(0, 2, 3, 0.1, 0.01); self.w_cyl_h = dspin(0.1, 100, 2, 10.0)
        self.w_scr_d = dspin(0.1, 100, 2, 2.0); self.w_scr_az = dspin(-360, 360, 1, 90.0)
        self.w_scr_w = dspin(0, 2, 3, 0.1, 0.01); self.w_scr_wd = dspin(0.1, 500, 1, 20.0); self.w_scr_h = dspin(0.1, 100, 2, 10.0)
        self.w_dish_r = dspin(0.2, 100, 2, 6.3); self.w_dish_d = dspin(0.05, 20, 2, 0.8, 0.1)
        self.w_dish_wr = dspin(0, 20, 2, 1.0, 0.1); self.w_dish_z = dspin(0, 20, 2, 0.6, 0.05)
        self.w_dish_floor = dspin(0, 1, 2, 0.7, 0.05); self.w_dish_fish = dspin(0, 1, 2, 0.15, 0.05)
        self.w_dish_refl = QtWidgets.QCheckBox('reflections in the water surface')
        walls = ('bowl', 'cylinder', 'screen')
        for rigs, rows in [(('bottom',), [('arena diameter (cm)', self.w_arena)]),
                           (('bowl',), [('outer diameter (cm)', self.w_bowl_d), ('wall (cm)', self.w_bowl_w)]),
                           (('cylinder',), [('inner radius (cm)', self.w_cyl_r), ('wall (cm)', self.w_cyl_w),
                                            ('wall height above floor (cm)', self.w_cyl_h)]),
                           (('screen',), [('distance, arena centre to screen (cm)', self.w_scr_d),
                                          ('direction of the screen (deg, ccw from +x)', self.w_scr_az),
                                          ('wall (cm)', self.w_scr_w), ('screen width (cm)', self.w_scr_wd),
                                          ('screen height above floor (cm)', self.w_scr_h)]),
                           (('dish',), [('water edge radius (cm)', self.w_dish_r), ('water depth (cm)', self.w_dish_d),
                                        ('curved wall radius (cm)', self.w_dish_wr),
                                        ('swimming depth, body centre above floor (cm)', self.w_dish_z),
                                        ('floor / wall grey (0-1)', self.w_dish_floor), ('fish grey (0-1)', self.w_dish_fish),
                                        ('', self.w_dish_refl)]),
                           (walls, [('', self.w_refr), ('refractive index, wall', self.w_nwall),
                                    ('refractive index, water', self.w_nwater)])]:
            for lab, w in rows:
                (w.toggled if isinstance(w, QtWidgets.QCheckBox) else w.valueChanged).connect(self.read_scene)
                lw = QtWidgets.QLabel(lab); f.addRow(lw, w)
                for rig in rigs:
                    self.rig_rows.setdefault(rig, []).append((lw, w))
        self.d_rig = self._dialog('Rig geometry', g)
        # observing fish: eyes, position, trajectory
        self.w_age = QtWidgets.QComboBox(); self.w_age.addItems(list(AGE_PRESETS) + ['custom'])
        self.w_age.activated.connect(self.apply_age)
        self.w_age_note = QtWidgets.QLabel(); self.w_age_note.setStyleSheet('color:#a33')
        g = QtWidgets.QGroupBox('Observing fish: eyes (follow the age preset until edited)'); f = QtWidgets.QFormLayout(g)
        self.w_eye = {}
        for k in EYE_KEYS:
            lab, lo, hi, dec = EYE_LABELS[k]
            w = dspin(lo, hi, dec, 0); w.valueChanged.connect(self.eye_edited); self.w_eye[k] = w; f.addRow(lab, w)
        g2 = QtWidgets.QGroupBox('Observing fish: position'); f = QtWidgets.QFormLayout(g2)
        self.w_pose = {k: dspin(-100, 100, 2, 0) if k != 'heading_deg' else dspin(-360, 360, 1, 90)
                       for k in ('x_cm', 'y_cm', 'heading_deg')}
        for k, w in self.w_pose.items():
            w.valueChanged.connect(self.read_scene)
            f.addRow({'x_cm': 'x (cm)', 'y_cm': 'y (cm)', 'heading_deg': 'heading (deg, ccw from +x)'}[k], w)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Load trajectory CSV...'); b.clicked.connect(self.load_traj); row.addWidget(b)
        b = QtWidgets.QPushButton('Clear'); b.clicked.connect(self.clear_traj); row.addWidget(b)
        self.w_traj = QtWidgets.QLabel('fixed pose')
        f.addRow(row); f.addRow('pose source', self.w_traj)
        self.d_fish = self._dialog('Observing fish', g, g2)
        # camera video of the observing fish
        g = QtWidgets.QGroupBox('Camera video of the observing fish (optional)'); f = QtWidgets.QFormLayout(g)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Load video...'); b.clicked.connect(self.load_video); row.addWidget(b)
        b = QtWidgets.QPushButton('Clear'); b.clicked.connect(self.clear_video); row.addWidget(b)
        f.addRow(row)
        self.v_path = QtWidgets.QLabel('none'); self.v_path.setWordWrap(True); f.addRow('file', self.v_path)
        self.v_kind = QtWidgets.QComboBox(); self.v_kind.addItem('centred on the fish (ROI movie)', 'fish')
        self.v_kind.addItem('whole arena in view', 'arena')
        self.v_center = QtWidgets.QComboBox(); self.v_center.addItem('eyes', 'eyes'); self.v_center.addItem('tracked point', 'tracked')
        self.v_fps = dspin(0.1, 10000, 2, 30); self.v_off = dspin(-1e6, 1e6, 3, 0, 0.1)
        self.v_ppc = dspin(1, 10000, 1, 100); self.v_cx = dspin(-1e5, 1e5, 1, 0); self.v_cy = dspin(-1e5, 1e5, 1, 0)
        self.v_flip = QtWidgets.QCheckBox('image rows run down (arena y up)')
        self.v_hw = dspin(0.1, 20, 2, 1.0, 0.1)
        self.v_overlay = QtWidgets.QCheckBox("show the fish's own body in the top view")
        self.v_panel = QtWidgets.QCheckBox('also show the movie as a separate panel')
        self.v_rows = []
        for lab, w in [('movie type', self.v_kind), ('movie centre is at the', self.v_center), ('movie fps', self.v_fps),
                       ('movie time at scene t = 0 (s)', self.v_off), ('pixels per cm', self.v_ppc),
                       ('arena centre x (px)', self.v_cx), ('arena centre y (px)', self.v_cy), ('', self.v_flip),
                       ('crop half width (cm)', self.v_hw), ('', self.v_overlay), ('', self.v_panel)]:
            if isinstance(w, QtWidgets.QComboBox):
                w.activated.connect(self.read_video)
            elif isinstance(w, QtWidgets.QCheckBox):
                w.toggled.connect(self.read_video)
            else:
                w.valueChanged.connect(self.read_video)
            lw = QtWidgets.QLabel(lab); f.addRow(lw, w); self.v_rows.append((lw, w))
        self.d_video = self._dialog('Camera video', g)
        self.video_src = None
        # view
        g = QtWidgets.QGroupBox('View and resolution'); f = QtWidgets.QFormLayout(g)
        self.w_pix = QtWidgets.QSpinBox(); self.w_pix.setRange(61, 801); self.w_pix.setSingleStep(20); self.w_pix.setKeyboardTracking(False)
        self.w_pix.valueChanged.connect(self.read_scene)
        self.w_xpix = QtWidgets.QSpinBox(); self.w_xpix.setRange(61, 1601); self.w_xpix.setSingleStep(100); self.w_xpix.setKeyboardTracking(False)
        self.w_xpix.valueChanged.connect(self.read_scene)
        self.w_hw = dspin(0.2, 50, 2, 1.5); self.w_hw.valueChanged.connect(self.read_scene)
        f.addRow('pixels per disc (live)', self.w_pix); f.addRow('pixels per disc (export)', self.w_xpix)
        f.addRow('top-view half width (cm)', self.w_hw)
        self.d_view = self._dialog('View and resolution', g)

        # ============================================================ selected stimulus: "more" dialog
        g = QtWidgets.QGroupBox('Selected stimulus'); self.ed = g; f = QtWidgets.QFormLayout(g)
        self.e_name = QtWidgets.QLineEdit(); self.e_name.editingFinished.connect(self.read_stim)
        self.e_frame = QtWidgets.QComboBox(); self.e_frame.addItems(['fish', 'arena']); self.e_frame.activated.connect(self.change_frame)
        self.e_major = dspin(0.001, 50, 4, 0.275, 0.01); self.e_minor = dspin(0.001, 50, 4, 0.0786, 0.01)
        self.e_color = dspin(0, 1, 2, 0, 0.1)
        self.e_dto = QtWidgets.QComboBox(); self.e_dto.addItems(['edge', 'center'])
        self.e_on = QtWidgets.QLineEdit(); self.e_on.setPlaceholderText('e.g. 2.8-5.4; 6-7   (empty = always)')
        for w in (self.e_major, self.e_minor, self.e_color):
            w.valueChanged.connect(self.read_stim)
        self.e_dto.activated.connect(self.read_stim); self.e_on.editingFinished.connect(self.read_stim)
        self.l_major = QtWidgets.QLabel('major axis (cm)'); self.l_minor = QtWidgets.QLabel('minor axis (cm)')
        self.e_anchor = dspin(0, 1, 3, S.FISH_CENTROID, 0.05); self.e_anchor.valueChanged.connect(self.read_stim)
        self.l_anchor = QtWidgets.QLabel('path point on body (0 head - 1 tail; %.3f = centroid)' % S.FISH_CENTROID)
        # random-dot kinematogram (advanced part)
        self.r_n = QtWidgets.QSpinBox(); self.r_n.setRange(1, 100000); self.r_n.setKeyboardTracking(False)
        self.r_d = dspin(0.001, 10, 4, 0.05, 0.01)
        self.r_seed = QtWidgets.QSpinBox(); self.r_seed.setRange(0, 10 ** 6)
        self.r_rows = []
        for lab, w in [('number of dots', self.r_n), ('dot diameter (cm)', self.r_d), ('random seed', self.r_seed)]:
            w.valueChanged.connect(self.read_stim); self.r_rows.append((QtWidgets.QLabel(lab), w))
        # grating (advanced part): dark and light stripe widths
        self.g_dark = dspin(0.001, 100, 3, 0.5, 0.05); self.g_light = dspin(0.001, 100, 3, 0.5, 0.05)
        self.g_rows = []
        for lab, w in [('dark stripe width (cm)', self.g_dark), ('light stripe width (cm)', self.g_light)]:
            w.valueChanged.connect(self.read_stim); self.g_rows.append((QtWidgets.QLabel(lab), w))
        self.l_color = QtWidgets.QLabel('grey (0 black - 1 white)')
        self.l_dto = QtWidgets.QLabel('distance measured to')
        f.addRow('name', self.e_name); f.addRow('locked to', self.e_frame)
        f.addRow(self.l_major, self.e_major); f.addRow(self.l_minor, self.e_minor); f.addRow(self.l_anchor, self.e_anchor)
        for lw, w in self.r_rows + self.g_rows:
            f.addRow(lw, w)
        f.addRow(self.l_color, self.e_color)
        f.addRow(self.l_dto, self.e_dto); f.addRow('shown during (s)', self.e_on)
        self.e_tab = QtWidgets.QTableWidget(); self.e_tab.itemChanged.connect(self.read_path)
        self.e_tab.setMinimumHeight(150); self.e_tab.setMinimumWidth(460)
        self.e_tab.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)   # all columns in view
        self.e_tab.horizontalHeader().setDefaultAlignment(QtCore.Qt.Alignment(QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap))
        self.l_tab = QtWidgets.QLabel('path keyframes (linear in between; editing them sets motion to "keyframes")')
        f.addRow(self.l_tab)
        self.e_tabnote = QtWidgets.QLabel(); self.e_tabnote.setWordWrap(True); self.e_tabnote.setStyleSheet('color:#555')
        f.addRow(self.e_tabnote)
        f.addRow(self.e_tab)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('+ keyframe'); b.clicked.connect(self.add_key); row.addWidget(b)
        b = QtWidgets.QPushButton('- keyframe'); b.clicked.connect(self.del_key); row.addWidget(b)
        b = QtWidgets.QPushButton('Load path CSV...'); b.clicked.connect(self.load_path); row.addWidget(b)
        f.addRow(row)
        self.d_more = self._dialog('More settings', g)

        # ============================================================ top bar
        top = QtWidgets.QFrame(); top.setFrameShape(QtWidgets.QFrame.StyledPanel)
        T = QtWidgets.QVBoxLayout(top); T.setContentsMargins(8, 6, 8, 6); T.setSpacing(4)
        r1 = QtWidgets.QHBoxLayout(); T.addLayout(r1)
        self._field(r1, 'Rig', self.w_rig)
        self._field(r1, 'Fish', self.w_age); r1.addWidget(self.w_age_note)
        self.w_view = QtWidgets.QComboBox(); self.w_view.addItems(['retina (lens-inverted)', 'visual field'])
        self.w_view.activated.connect(self.read_scene)
        self._field(r1, 'View', self.w_view)
        r1.addStretch(1)
        b = QtWidgets.QToolButton(); b.setText('Advanced ▾'); b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(b)
        for name, d in [('Rig geometry...', self.d_rig), ('Observing fish: eyes, position, trajectory...', self.d_fish),
                        ('Camera video...', self.d_video), ('View and resolution...', self.d_view),
                        ('Scene name and video fps...', self.d_scene)]:
            m.addAction(name, lambda d=d, b=b: self._show(d, b))
        b.setMenu(m); r1.addWidget(b); self.b_adv = b
        b = QtWidgets.QToolButton(); b.setText('Export ▾'); b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(b)
        m.addAction('Export MP4...', self.export_mp4); m.addAction('Export frame as PDF...', self.export_pdf)
        m.addSeparator(); m.addAction('Save scene', self.save); m.addAction('Save scene as...', self.save_as)
        b.setMenu(m); r1.addWidget(b)
        # stimulus picker
        r2 = QtWidgets.QHBoxLayout(); T.addLayout(r2)
        self.w_list = StimCombo(); self.w_list.setMinimumWidth(200)
        self.w_list.currentIndexChanged.connect(self.select_stim)
        self._field(r2, 'Stimulus', self.w_list)
        b = QtWidgets.QToolButton(); b.setText('+ add ▾'); b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(b)
        for name, shp in ADD_TYPES:
            m.addAction(name, lambda shp=shp: self.add_stim(shp))
        b.setMenu(m); r2.addWidget(b)
        self.b_dup = QtWidgets.QPushButton('duplicate'); self.b_dup.clicked.connect(self.dup_stim); r2.addWidget(self.b_dup)
        self.b_del = QtWidgets.QPushButton('remove'); self.b_del.clicked.connect(self.del_stim); r2.addWidget(self.b_del)
        self.b_more = QtWidgets.QPushButton('more ▾'); self.b_more.clicked.connect(lambda: self._show(self.d_more, self.b_more))
        r2.addWidget(self.b_more)
        self.q_none = QtWidgets.QLabel('No stimulus yet: use "+ add".'); self.q_none.setStyleSheet('color:#555')
        r2.addWidget(self.q_none); r2.addStretch(1)
        # essential controls of the selected stimulus (two rows; shown per stimulus type)
        rA, rB = QtWidgets.QHBoxLayout(), QtWidgets.QHBoxLayout(); T.addLayout(rA); T.addLayout(rB)
        # object type and size
        self.q_type = QtWidgets.QComboBox(); self.q_type.addItems(list(OBJECTS)); self.q_type.activated.connect(self.change_type)
        self.f_type = self._field(rA, 'object', self.q_type)
        self.q_size = dspin(0.001, 50, 3, 0.2, 0.05)
        self.f_size = self._field(rA, 'size', self.q_size, 'cm')
        self.q_shape = QtWidgets.QToolButton(); self.q_shape.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        sm = QtWidgets.QMenu(self.q_shape); sw = QtWidgets.QWidget(); sf = QtWidgets.QFormLayout(sw)
        self.s_w = dspin(0.001, 50, 3, 0.275, 0.05); self.s_h = dspin(0.001, 50, 3, 0.079, 0.01)
        self.s_o = dspin(-360, 360, 1, 90, 15)
        self.s_ol = QtWidgets.QLabel('orientation (deg)')
        sf.addRow('width (long axis, cm)', self.s_w); sf.addRow('height (short axis, cm)', self.s_h); sf.addRow(self.s_ol, self.s_o)
        wa = QtWidgets.QWidgetAction(sm); wa.setDefaultWidget(sw); sm.addAction(wa); self.q_shape.setMenu(sm)
        self.f_shape = self._field(rA, 'shape', self.q_shape)
        # where
        self.q_p1 = dspin(-1000, 1000, 2, -60, 5); self.q_p2 = dspin(-1000, 1000, 3, 0.9, 0.1)
        self.f_p1 = self._field(rA, 'azimuth', self.q_p1, 'deg'); self.f_p2 = self._field(rA, 'distance', self.q_p2, 'cm')
        # grating on the bowl: flat sheet or bars around the fish (axis)
        self.q_geom = QtWidgets.QComboBox()
        self.q_geom.addItem('around the fish (fixed angle)', 'drum'); self.q_geom.addItem('flat sheet on the bowl', 'sheet')
        self.q_geom.activated.connect(self.change_geometry); self.f_geom = self._field(rA, 'bars', self.q_geom)
        self.q_axis = QtWidgets.QComboBox()
        for k, v in S.DRUM_AXES.items():
            self.q_axis.addItem('%s: %s' % (k, v), k)
        self.q_axis.activated.connect(self.read_quick); self.f_axis = self._field(rA, 'axis', self.q_axis)
        # grating / dot field: direction, speed, stripe width
        self.q_dir = dspin(-360, 360, 1, 90, 15); self.f_dir = self._field(rA, 'direction', self.q_dir, 'deg')
        self.q_speed = dspin(-1000, 1000, 2, 1.0, 0.1); self.f_speed = self._field(rA, 'speed', self.q_speed, 'cm/s')
        self.q_width = dspin(0.001, 100, 3, 0.5, 0.05); self.f_width = self._field(rA, 'stripe width', self.q_width, 'cm')
        self.q_coh = dspin(0, 1, 2, 0.5, 0.05); self.f_coh = self._field(rA, 'coherence', self.q_coh)
        self.q_noise = QtWidgets.QComboBox()
        for k, v in S.RDK_NOISE.items():
            self.q_noise.addItem(v, k)
        self.q_noise.setToolTip('what the noise dots do during their life: step in their own random direction, step in a\n'
                                'new random direction every update, or jump to a random place every update (flickers)')
        self.q_noise.activated.connect(self.read_quick)
        self.f_noise = self._field(rA, 'noise dots', self.q_noise)
        self.q_hz = dspin(0.1, 1000, 1, 30, 1); self.f_hz = self._field(rB, 'update', self.q_hz, 'Hz')
        self.q_life = dspin(0, 1e6, 0, 67, 10); self.f_life = self._field(rB, 'lifetime', self.q_life, 'ms')
        self.q_rnote = QtWidgets.QLabel(); self.q_rnote.setStyleSheet('color:#555'); rB.addWidget(self.q_rnote)
        # fish
        self.q_fload = QtWidgets.QPushButton('Load tracks...'); self.q_fload.clicked.connect(self.import_fish); rA.addWidget(self.q_fload)
        self.q_fsum = QtWidgets.QLabel(); self.q_fsum.setStyleSheet('color:#555'); rA.addWidget(self.q_fsum)
        # motion of a single object
        self.q_motion = QtWidgets.QComboBox()
        for lab, k in MOTION_ITEMS:
            self.q_motion.addItem(lab, k)
        self.q_motion.activated.connect(self.read_quick)
        self.f_motion = self._field(rB, 'motion', self.q_motion)
        self.q_end = dspin(-1000, 1000, 2, -30, 5); self.f_end = self._field(rB, 'to', self.q_end)
        self.q_mdir = dspin(-360, 360, 1, 90, 15); self.f_mdir = self._field(rB, 'direction', self.q_mdir, 'deg')
        self.q_mspeed = dspin(-100, 100, 2, 1.0, 0.1); self.f_mspeed = self._field(rB, 'speed', self.q_mspeed, 'cm/s')
        self.q_t0 = dspin(0, 1e5, 2, 0, 0.5); self.f_t0 = self._field(rB, 'start', self.q_t0, 's')
        self.q_mdur = dspin(0.01, 1e5, 2, 2.0, 0.5); self.f_mdur = self._field(rB, 'duration', self.q_mdur, 's')
        rA.addStretch(1); rB.addStretch(1)
        for w in (self.q_size, self.s_w, self.s_h, self.s_o, self.q_p1, self.q_p2, self.q_dir, self.q_speed, self.q_width,
                  self.q_coh, self.q_hz, self.q_life, self.q_end, self.q_mdir, self.q_mspeed, self.q_t0, self.q_mdur):
            w.valueChanged.connect(self.read_quick)
        self.quick = [self.f_geom, self.f_axis, self.f_type, self.f_size, self.f_shape, self.f_p1, self.f_p2, self.f_dir, self.f_speed, self.f_width,
                      self.f_coh, self.f_noise, self.f_hz, self.f_life, self.q_rnote, self.q_fload, self.q_fsum, self.f_motion, self.f_end,
                      self.f_mdir, self.f_mspeed, self.f_t0, self.f_mdur]

        # ============================================================ picture and time
        self.fig = Figure(figsize=(8, 3.2), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig); self.ff = FrameFigure(self.fig, font_scale=1.6)
        row = QtWidgets.QHBoxLayout()
        self.b_play = QtWidgets.QPushButton('Play'); self.b_play.clicked.connect(self.toggle_play); row.addWidget(self.b_play)
        self.w_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.w_slider.valueChanged.connect(self.slide); row.addWidget(self.w_slider, 1)
        self.w_pmode = QtWidgets.QComboBox(); self.w_pmode.addItems(['every frame', 'real time (skips frames)'])
        self.w_pmode.setToolTip('every frame: no frame is skipped, so apparent motion (moving dots, bout steps) is right,\n'
                                'but playback is slower than real time when drawing cannot keep up')
        row.insertWidget(1, self.w_pmode)
        self.w_tlab = QtWidgets.QLabel('t = 0.00 s'); row.addWidget(self.w_tlab)
        self.w_dur = dspin(0.1, 3600, 2, 8); self.w_dur.valueChanged.connect(self.read_scene)
        row.addWidget(QtWidgets.QLabel('of')); row.addWidget(self.w_dur); row.addWidget(QtWidgets.QLabel('s'))
        central = QtWidgets.QWidget(); C = QtWidgets.QVBoxLayout(central)
        C.addWidget(top); C.addWidget(self.canvas, 1); C.addLayout(row)
        self.setCentralWidget(central)

    # ------------------------------------------------------------------ scene <-> widgets
    def load_into_widgets(self):
        sc, self._busy = self.sc, True
        self.setWindowTitle('retina_app - %s' % (self.path or 'unsaved'))
        self.w_name.setText(sc.get('name', '')); self.w_dur.setValue(sc['duration_s']); self.w_fps.setValue(sc['fps'])
        rg = sc['rig']
        self.w_rig.setCurrentIndex(max(0, self.w_rig.findData(rg['type'])))
        shown = {id(w) for lw, w in self.rig_rows.get(rg['type'], [])}
        for rig, rows in self.rig_rows.items():
            for lw, w in rows:
                lw.setVisible(id(w) in shown); w.setVisible(id(w) in shown)
        self.w_arena.setValue(rg['arena_diameter_cm']); self.w_bg.setValue(rg['background'])
        self.w_bowl_d.setValue(rg['bowl_outer_diameter_cm']); self.w_bowl_w.setValue(rg['bowl_wall_cm'])
        self.w_refr.setChecked(rg['refraction']); self.w_nwall.setValue(rg['n_wall']); self.w_nwater.setValue(rg['n_water'])
        self.w_cyl_r.setValue(rg['cyl_inner_radius_cm']); self.w_cyl_w.setValue(rg['cyl_wall_cm']); self.w_cyl_h.setValue(rg['cyl_height_cm'])
        self.w_scr_d.setValue(rg['screen_distance_cm']); self.w_scr_az.setValue(rg['screen_az_deg'])
        self.w_scr_w.setValue(rg['screen_wall_cm']); self.w_scr_wd.setValue(rg['screen_width_cm']); self.w_scr_h.setValue(rg['screen_height_cm'])
        self.w_dish_r.setValue(rg['dish_water_radius_cm']); self.w_dish_d.setValue(rg['dish_depth_cm'])
        self.w_dish_wr.setValue(rg['dish_wall_radius_cm']); self.w_dish_z.setValue(rg['dish_fish_z_cm'])
        self.w_dish_floor.setValue(rg['dish_floor']); self.w_dish_fish.setValue(rg['dish_fish']); self.w_dish_refl.setChecked(rg['dish_reflections'])
        self.w_bg.setEnabled(rg['type'] != 'dish')
        self.fill_video()
        self.e_frame.clear(); self.e_frame.addItems(list(RIG_FRAMES[rg['type']]))
        age = sc['fish'].get('age', 'custom')
        self.w_age.setCurrentText(age if age in AGE_PRESETS else 'custom')
        note = AGE_PRESETS.get(age, {}).get('note', '')
        self.w_age_note.setText('(placeholder eye values)' if 'PLACEHOLDER' in note else '')
        self.w_age_note.setToolTip(note)
        for k, w in self.w_eye.items(): w.setValue(sc['fish']['eye'][k])
        for k, w in self.w_pose.items(): w.setValue(sc['fish']['pose'][k])
        tr = sc['fish'].get('trajectory')
        self.w_traj.setText('trajectory (%d samples)' % len(tr['t']) if tr else 'fixed pose')
        self.w_view.setCurrentIndex(0 if sc['view']['retina_orientation'] else 1)
        self.w_pix.setValue(sc['view']['pixels']); self.w_xpix.setValue(sc['view'].get('export_pixels', 801))
        self.w_hw.setValue(sc['view']['topview_halfwidth_cm'])
        self.w_list.blockSignals(True); self.w_list.clear()
        for st in sc['stimuli']:
            self.w_list.addItem(st['name'])
        self.w_list.setCurrentIndex(0 if sc['stimuli'] else -1); self.w_list.blockSignals(False)
        if any(s['shape'] == 'rdk' for s in sc['stimuli']):
            self.w_pmode.setCurrentIndex(0)
        self._busy = False
        self.select_stim(self.w_list.currentRow())
        self.set_slider()
        self.redraw()

    def read_scene(self):
        if self._busy: return
        sc = self.sc
        sc['name'] = self.w_name.text(); sc['duration_s'] = self.w_dur.value(); sc['fps'] = self.w_fps.value()
        sc['rig'].update(arena_diameter_cm=self.w_arena.value(), background=self.w_bg.value(),
                         bowl_outer_diameter_cm=self.w_bowl_d.value(), bowl_wall_cm=self.w_bowl_w.value(),
                         refraction=self.w_refr.isChecked(), n_wall=self.w_nwall.value(), n_water=self.w_nwater.value(),
                         cyl_inner_radius_cm=self.w_cyl_r.value(), cyl_wall_cm=self.w_cyl_w.value(), cyl_height_cm=self.w_cyl_h.value(),
                         screen_distance_cm=self.w_scr_d.value(), screen_az_deg=self.w_scr_az.value(),
                         screen_wall_cm=self.w_scr_w.value(), screen_width_cm=self.w_scr_wd.value(),
                         screen_height_cm=self.w_scr_h.value(),
                         dish_water_radius_cm=self.w_dish_r.value(), dish_depth_cm=self.w_dish_d.value(),
                         dish_wall_radius_cm=self.w_dish_wr.value(), dish_fish_z_cm=self.w_dish_z.value(),
                         dish_floor=self.w_dish_floor.value(), dish_fish=self.w_dish_fish.value(),
                         dish_reflections=self.w_dish_refl.isChecked())
        for k, w in self.w_pose.items(): sc['fish']['pose'][k] = w.value()
        sc['view'].update(retina_orientation=self.w_view.currentIndex() == 0, pixels=self.w_pix.value() | 1,
                          export_pixels=self.w_xpix.value() | 1, topview_halfwidth_cm=self.w_hw.value())
        self.fill_quick(self.cur())                           # visual angles depend on the rig / pose
        self.set_slider(); self.redraw_timer.start()

    def change_rig(self):
        new, old = self.w_rig.currentData(), self.sc['rig']['type']
        if new is None or new == old: return
        self.sc['rig']['type'] = new
        moved = []
        for i, st in enumerate(self.sc['stimuli']):            # each stimulus remembers its settings per rig
            mem = st.pop('_by_rig', {})
            mem[old] = copy.deepcopy(st)
            if new in mem:
                st2 = copy.deepcopy(mem[new])
            elif st['frame'] in RIG_FRAMES[new] or st['shape'] == 'fish':
                st2 = copy.deepcopy(st)                        # still fits (fish tracks are kept as they are)
            else:
                st2 = S.convert_stimulus(st, RIG_FRAMES[new][0], S.fish_pose(self.sc, 0.0)[2])
                if st2['shape'] in OBJECTS:
                    st2['motion'] = S.motion_from_path(st2)
                moved.append(st2['name'])
            st2['_by_rig'] = mem
            self.sc['stimuli'][i] = st2
        v, e = self.sc['view'], self.sc['fish']['eye']
        if abs(v['topview_halfwidth_cm'] - RIG_VIEW[old]['topview_halfwidth_cm']) < 1e-9:  # untouched: use the new rig's default
            v['topview_halfwidth_cm'] = RIG_VIEW[new]['topview_halfwidth_cm']
        if abs(e['eye_height_cm'] - RIG_VIEW[old]['eye_height_cm']) < 1e-9:
            e['eye_height_cm'] = RIG_VIEW[new]['eye_height_cm']
        self.load_into_widgets()
        if moved:
            self.statusBar().showMessage('moved to this rig (default place, same settings): %s. Switching back restores '
                                         'them as they were.' % ', '.join(moved), 15000)

    def apply_age(self):
        age = self.w_age.currentText()
        if age in AGE_PRESETS:
            self.sc['fish']['age'] = age
            self.sc['fish']['eye'] = {k: AGE_PRESETS[age][k] for k in EYE_KEYS}
            self.load_into_widgets()
        else:
            self._show(self.d_fish, self.w_age)               # custom: edit the eye values

    def eye_edited(self):
        if self._busy: return
        for k, w in self.w_eye.items(): self.sc['fish']['eye'][k] = w.value()
        age = self.sc['fish'].get('age')
        if age in AGE_PRESETS and any(abs(AGE_PRESETS[age][k] - self.sc['fish']['eye'][k]) > 1e-9 for k in EYE_KEYS):
            self.sc['fish']['age'] = 'custom'; self._busy = True; self.w_age.setCurrentText('custom'); self._busy = False
        self.fill_quick(self.cur())
        self.redraw_timer.start()

    def load_traj(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Trajectory CSV (t, x_cm, y_cm, heading_deg)', '', 'CSV (*.csv)')
        if not p: return
        try:
            self.sc['fish']['trajectory'] = S.load_trajectory_csv(p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Trajectory', str(e)); return
        self.load_into_widgets()

    def clear_traj(self):
        self.sc['fish']['trajectory'] = None; self.load_into_widgets()

    # ------------------------------------------------------------------ camera video
    def video_source(self):
        v = self.sc.get('video')
        if not V.movie_path(self.sc):
            return None
        if self.video_src is None or self.video_src.path != v['path']:
            if self.video_src is not None:
                self.video_src.close()
            self.video_src = V.VideoSource(v['path'])
        return self.video_src

    def load_video(self, p=None):
        if not p:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Camera video of the observing fish', '',
                                                         'Movies (*.mp4 *.avi *.mov *.mkv);;All files (*)')
        if not p: return
        try:
            fps, (w, h), n = V.video_info(p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Video', str(e)); return
        v = dict(V.DEFAULT_VIDEO, **(self.sc.get('video') or {}))
        v.update(path=p, fps=fps, cx_px=(w - 1) / 2, cy_px=(h - 1) / 2)
        v['kind'] = 'fish' if max(w, h) < 400 else 'arena'               # small frames: an ROI movie around the fish
        self.sc['video'] = v
        self.fill_video(); self.redraw()
        self.statusBar().showMessage('video %d x %d px, header %.2f fps%s: check fps, scale and offset'
                                     % (w, h, fps, ', %d frames' % n if n else ''))

    def clear_video(self):
        self.sc['video'] = None
        if self.video_src is not None:
            self.video_src.close(); self.video_src = None
        self.fill_video(); self.redraw()

    def fill_video(self):
        v = self.sc.get('video')
        on = bool(v and v.get('path'))
        b0, self._busy = self._busy, True
        self.v_path.setText(v['path'] if on else 'none')
        v = dict(V.DEFAULT_VIDEO, **(v or {}))
        self.v_kind.setCurrentIndex(max(0, self.v_kind.findData(v['kind'])))
        self.v_center.setCurrentIndex(max(0, self.v_center.findData(v['center_point'])))
        self.v_fps.setValue(v['fps']); self.v_off.setValue(v['offset_s']); self.v_ppc.setValue(v['px_per_cm'])
        self.v_cx.setValue(v['cx_px']); self.v_cy.setValue(v['cy_px']); self.v_flip.setChecked(v['flip_y'])
        self.v_hw.setValue(v['crop_halfwidth_cm']); self.v_overlay.setChecked(v['overlay']); self.v_panel.setChecked(v['panel'])
        for lw, w in self.v_rows:
            show = on and not (v['kind'] == 'fish' and w in (self.v_cx, self.v_cy)) and not (v['kind'] == 'arena' and w is self.v_center)
            lw.setVisible(show); w.setVisible(show)
        self._busy = b0

    def read_video(self):
        if self._busy or not self.sc.get('video'): return
        self.sc['video'].update(kind=self.v_kind.currentData(), center_point=self.v_center.currentData(),
                                fps=self.v_fps.value(), offset_s=self.v_off.value(), px_per_cm=self.v_ppc.value(),
                                cx_px=self.v_cx.value(), cy_px=self.v_cy.value(), flip_y=self.v_flip.isChecked(),
                                crop_halfwidth_cm=self.v_hw.value(), overlay=self.v_overlay.isChecked(),
                                panel=self.v_panel.isChecked())
        self.fill_video(); self.redraw_timer.start()

    # ------------------------------------------------------------------ stimuli: list
    def cur(self):
        i = self.w_list.currentRow()
        return self.sc['stimuli'][i] if 0 <= i < len(self.sc['stimuli']) else None

    def add_stim(self, shape):
        n = sum(s['shape'] == shape for s in self.sc['stimuli']) + 1
        st = S.new_stimulus(shape, frame=RIG_FRAMES[self.sc['rig']['type']][0],
                            name='%s %d' % ({'rdk': 'moving dots'}.get(shape, shape), n),
                            duration=self.sc['duration_s'])
        if shape in OBJECTS:
            st['motion'] = S.motion_from_path(st)
        if shape == 'rdk':
            self.w_pmode.setCurrentIndex(0)                    # apparent motion needs every frame
        self.sc['stimuli'].append(st)
        self.w_list.addItem(st['name']); self.w_list.setCurrentRow(len(self.sc['stimuli']) - 1)
        self.redraw_timer.start()

    def dup_stim(self):
        st = self.cur()
        if st is None: return
        st = copy.deepcopy(st); st['name'] += ' copy'; self.sc['stimuli'].append(st)
        self.w_list.addItem(st['name']); self.w_list.setCurrentRow(len(self.sc['stimuli']) - 1); self.redraw_timer.start()

    def del_stim(self):
        i = self.w_list.currentRow()
        if i < 0: return
        del self.sc['stimuli'][i]; self.w_list.takeItem(i)
        self.select_stim(self.w_list.currentRow()); self.redraw_timer.start()

    def change_type(self):
        """Object type dot / ellipse / bar: keep where and how it moves, take the new type's default size."""
        st = self.cur()
        new = self.q_type.currentText()
        if st is None or self._busy or st['shape'] == new: return
        d = S.new_stimulus(new, frame=st['frame'])
        for k in ('diameter_cm', 'major_cm', 'minor_cm'):
            st.pop(k, None)
            if k in d: st[k] = d[k]
        if st['name'].startswith(st['shape'] + ' '):
            st['name'] = new + st['name'][len(st['shape']):]
            self.w_list.currentItem().setText(st['name'])
        st['shape'] = new
        self.select_stim(self.w_list.currentRow()); self.redraw_timer.start()

    def change_geometry(self, *_):
        """Bowl grating: bars around the fish (angular) <-> flat sheet wrapped onto the bowl."""
        st = self.cur()
        if st is None or self._busy: return
        g = self.q_geom.currentData()
        st['geometry'] = g
        if g == 'drum':
            st.setdefault('axis', 'yaw'); st.setdefault('period_deg', 30.0); st.setdefault('speed_deg_s', 30.0)
            if st['shape'] == 'rdk':
                st.setdefault('diameter_deg', 3.0)
        self.fill_quick(st); self.fill_more(st); self.redraw_timer.start()

    # ------------------------------------------------------------------ stimuli: selected (top bar + "more")
    def select_stim(self, i=None):
        st = self.cur()
        has = st is not None
        for w in (self.b_dup, self.b_del, self.b_more):
            w.setEnabled(has)
        self.q_none.setVisible(not has); self.ed.setEnabled(has)
        self.fill_quick(st)
        if not has:
            self.d_more.setWindowTitle('More settings'); return
        self.d_more.setWindowTitle('More settings: %s' % st['name'])
        if st['shape'] in OBJECTS and 'motion' not in st:
            st['motion'] = S.motion_from_path(st)
        self.fill_more(st)

    def fill_more(self, st):
        """The advanced settings of the selected stimulus ("more" dialog)."""
        b0, self._busy = self._busy, True
        self.e_name.setText(st['name'])
        if self.e_frame.findText(st['frame']) < 0: self.e_frame.addItem(st['frame'])
        self.e_frame.setCurrentText(st['frame'])
        shp = st['shape']
        size_rows = shp == 'fish' or (shp == 'rdk' and not S.is_drum(st))   # other types: size is on the top bar
        self.l_major.setText({'fish': 'body length (cm)', 'rdk': 'field length, along the motion (cm)'}.get(shp, ''))
        self.l_minor.setText({'fish': 'max body width (cm)', 'rdk': 'field width, across (cm)'}.get(shp, ''))
        for w in (self.l_major, self.e_major, self.l_minor, self.e_minor):
            w.setVisible(size_rows)
        if shp == 'fish':
            self.e_major.setValue(st['body_length_cm']); self.e_minor.setValue(S.fish_width(st))
            self.e_anchor.setValue(st.get('anchor_frac', 0.0))
        elif shp == 'rdk':
            self.e_major.setValue(st['major_cm']); self.e_minor.setValue(st['minor_cm'])
        self.e_anchor.setVisible(shp == 'fish'); self.l_anchor.setVisible(shp == 'fish')
        for lw, w in self.r_rows:
            lw.setVisible(shp == 'rdk'); w.setVisible(shp == 'rdk')
        if shp == 'rdk':
            self.r_n.setValue(st['n_dots']); self.r_seed.setValue(st.get('seed', 1))
            dr = S.is_drum(st)
            self.r_rows[1][0].setText('dot diameter (deg)' if dr else 'dot diameter (cm)')
            self.r_d.setValue(st.get('diameter_deg', 3.0) if dr else st['diameter_cm'])
        sheet = shp == 'grating' and not S.is_drum(st)
        for lw, w in self.g_rows:
            lw.setVisible(sheet); w.setVisible(sheet)
        if sheet:
            du = st.get('duty', 0.5)
            self.g_dark.setValue(st['period_cm'] * du); self.g_light.setValue(st['period_cm'] * (1 - du))
        self.l_color.setText({'grating': 'dark stripe grey (0 black - 1 white)', 'rdk': 'dot grey (0 black - 1 white)'}.get(
            shp, 'grey (0 black - 1 white)'))
        self.e_color.setValue(st['color']); self.e_dto.setCurrentText(st.get('distance_to', 'edge'))
        dto = st['frame'] == 'fish' and shp in OBJECTS + ('fish',)
        self.e_dto.setVisible(dto); self.l_dto.setVisible(dto)
        self.e_on.setText(fmt_on(st.get('on') or []))
        self.fill_table(st)
        self._busy = b0

    def fill_quick(self, st):
        """The essential controls of the selected stimulus on the top bar."""
        for w in self.quick:
            w.setVisible(False)
        if st is None: return
        b0, self._busy = self._busy, True
        shp, fr = st['shape'], st['frame']
        show = lambda *ws: [w.setVisible(True) for w in ws]
        dhelp = DIR_HELP.get(fr, '0 right, 90 up')
        self.f_geom.lab.setText('bars' if shp == 'grating' else 'dots')
        if S.is_drum(st):
            show(self.f_geom, self.f_axis, self.f_speed)
            self.q_geom.setCurrentIndex(0)
            ax = st.get('axis', 'yaw'); self.q_axis.setCurrentIndex(max(0, self.q_axis.findData(ax)))
            self.q_speed.setValue(st.get('speed_deg_s', 0.0)); self.f_speed.suf.setText('deg/s (%s)' % S.DRUM_SIGN[ax])
            if shp == 'grating':
                show(self.f_width)
                du = st.get('duty', 0.5); self.q_width.setValue(st.get('period_deg', 30.0) * du)
                self.f_width.lab.setText('stripe width' if abs(du - 0.5) < 1e-6 else 'dark stripe width')
                self.f_width.suf.setText('deg')
            else:
                show(self.f_coh, self.f_noise, self.f_hz, self.f_life, self.q_rnote)
                self.q_coh.setValue(st['coherence']); self.q_hz.setValue(st['update_hz'])
                self.q_noise.setCurrentIndex(max(0, self.q_noise.findData(st.get('noise', 'direction'))))
                self.q_life.setValue(st.get('lifetime_ms', 1000.0 * S.rdk_lifetime_updates(st) / st['update_hz']))
                self.rdk_note(st)
            self._busy = b0
            return
        if shp in ('grating', 'rdk') and fr == 'bowl':
            show(self.f_geom); self.q_geom.setCurrentIndex(1)
        if shp in ('grating', 'rdk'):
            self.f_speed.suf.setText('cm/s')
            show(self.f_dir, self.f_speed)
            if fr in ('arena', 'bowl'):                        # also say what it is for the fish
                df = (S.direction_to_fish(st, S.fish_pose(self.sc, self.t)[2]) + 180) % 360 - 180
                dhelp += '; for the fish now: %s' % ('forward' if abs(df) < 1 else 'backward' if abs(abs(df) - 180) < 1 else
                                                     '%.0f\u00b0 %s' % (abs(df), 'right' if df > 0 else 'left'))
            self.f_dir.suf.setText('deg (%s)' % dhelp)
            self.q_dir.setValue(S.motion_direction(st, S.fish_pose(self.sc, 0.0)[2])); self.q_speed.setValue(st.get('speed_cm_s', 0.0))
        if shp == 'grating':
            show(self.f_width)
            du = st.get('duty', 0.5); w = st['period_cm'] * du
            self.q_width.setValue(w)
            self.f_width.lab.setText('stripe width' if abs(du - 0.5) < 1e-6 else 'dark stripe width')
            self.f_width.suf.setText('cm (≈ %.1f°)' % S.visual_angle_deg(w, S.view_distance_cm(self.sc)))
        elif shp == 'rdk':
            show(self.f_coh, self.f_noise, self.f_hz, self.f_life, self.q_rnote)
            self.q_coh.setValue(st['coherence']); self.q_hz.setValue(st['update_hz'])
            self.q_noise.setCurrentIndex(max(0, self.q_noise.findData(st.get('noise', 'direction'))))
            self.q_life.setValue(st.get('lifetime_ms', 1000.0 * S.rdk_lifetime_updates(st) / st['update_hz']))
            self.rdk_note(st)
        elif shp in OBJECTS:
            m = st.get('motion') or S.motion_from_path(st)
            show(self.f_type, self.f_motion)
            self.q_type.setCurrentText(shp)
            dist = self.object_distance(st)
            if shp == 'dot':
                show(self.f_size)
                self.q_size.setValue(st['diameter_cm'])
                self.f_size.suf.setText('cm (≈ %.1f°)' % S.visual_angle_deg(st['diameter_cm'], dist))
            else:
                show(self.f_shape)
                self.s_w.setValue(st['major_cm']); self.s_h.setValue(st['minor_cm']); self.s_o.setValue(m.get('orient_deg', 0.0))
                self.s_ol.setText('orientation (deg, %s)' % ('90 = along the arc, 0 = pointing at the fish' if fr == 'fish'
                                                             else 'ccw from arena +x' if fr == 'arena' else '0 = horizontal'))
                self.q_shape.setText('%.3g × %.3g cm (≈ %.1f° × %.1f°), %g° ▾' % (
                    st['major_cm'], st['minor_cm'], S.visual_angle_deg(st['major_cm'], dist),
                    S.visual_angle_deg(st['minor_cm'], dist), m.get('orient_deg', 0.0)))
            self.q_motion.setCurrentIndex(max(0, self.q_motion.findData(m['type'])))
            if m['type'] != 'custom':
                (l1, u1), (l2, u2), endlab = WHERE[fr]
                show(self.f_p1, self.f_p2)
                self.f_p1.lab.setText(l1 if m['type'] != 'sweep' else l1 + ' from'); self.f_p1.suf.setText(u1)
                self.f_p2.lab.setText(l2); self.f_p2.suf.setText(u2)
                self.q_p1.setValue(m['p1']); self.q_p2.setValue(m['p2'])
                if m['type'] == 'sweep':
                    show(self.f_end, self.f_t0, self.f_mdur)
                    self.f_end.lab.setText(endlab); self.q_end.setValue(m.get('p1_end', m['p1']))
                elif m['type'] == 'line':
                    show(self.f_mdir, self.f_mspeed, self.f_t0, self.f_mdur)
                    self.f_mdir.suf.setText('deg (%s)' % dhelp)
                    self.q_mdir.setValue(m.get('dir_deg', 90.0)); self.q_mspeed.setValue(m.get('speed', 1.0))
                self.q_t0.setValue(m.get('t0', 0.0)); self.q_mdur.setValue(m.get('dur', 2.0))
        elif shp == 'fish':
            show(self.q_fload, self.q_fsum)
            n = len(st['path'])
            tr = self.sc['fish'].get('trajectory')
            self.q_fsum.setText('%s: %s;  observer: %s' % (
                st['name'], 'tracked, %d samples' % n if n > 1 else 'still',
                'tracked, %d samples' % len(tr['t']) if tr else 'fixed pose (Advanced ▾ > Observing fish)'))
        self._busy = b0

    def object_distance(self, st):
        """Eye-to-object distance used for the visual angle shown next to a size."""
        if st['frame'] == 'arena':
            c = S.interp(st, 0.0)
            x, y, _ = S.fish_pose(self.sc, 0.0)
            return float(np.sqrt((c['x_cm'] - x) ** 2 + (c['y_cm'] - y) ** 2 + self.sc['fish']['eye']['eye_height_cm'] ** 2))
        return S.view_distance_cm(self.sc, st)

    def rdk_note(self, st):
        N = S.rdk_lifetime_updates(st)
        self.q_rnote.setText('no limit: each dot keeps moving' if N == 0 else
                             '= %d update%s: each dot makes %d jump%s, then reappears elsewhere'
                             % (N, 's' * (N > 1), N - 1, 's' * (N != 2)))

    def read_quick(self, *_):
        """Top-bar edit -> stimulus."""
        st = self.cur()
        if st is None or self._busy: return
        shp = st['shape']
        if S.is_drum(st):
            st['axis'] = self.q_axis.currentData(); st['speed_deg_s'] = self.q_speed.value()
            if shp == 'grating':
                st['period_deg'] = self.q_width.value() / st.get('duty', 0.5)
            else:
                st.update(coherence=self.q_coh.value(), update_hz=self.q_hz.value(), lifetime_ms=self.q_life.value(),
                          noise=self.q_noise.currentData())
                st.pop('lifetime', None); self.rdk_note(st)
            self.f_speed.suf.setText('deg/s (%s)' % S.DRUM_SIGN[st['axis']])
            self.redraw_timer.start()
            return
        if shp in ('grating', 'rdk'):
            S.set_motion_direction(st, self.q_dir.value(), S.fish_pose(self.sc, 0.0)[2]); st['speed_cm_s'] = self.q_speed.value()
        if shp == 'grating':
            du = st.get('duty', 0.5); st['period_cm'] = self.q_width.value() / du
        elif shp == 'rdk':
            st.update(coherence=self.q_coh.value(), update_hz=self.q_hz.value(), lifetime_ms=self.q_life.value(),
                      noise=self.q_noise.currentData())
            st.pop('lifetime', None)
        elif shp in OBJECTS:
            if shp == 'dot':
                st['diameter_cm'] = self.q_size.value()
            else:
                st['major_cm'], st['minor_cm'] = self.s_w.value(), self.s_h.value()
            m = st.setdefault('motion', S.motion_from_path(st))
            old, m['type'] = m['type'], self.q_motion.currentData()
            if m['type'] != 'custom':
                if old != 'custom':                             # read the fields that were on screen
                    m.update(p1=self.q_p1.value(), p2=self.q_p2.value(), t0=self.q_t0.value(), dur=self.q_mdur.value())
                    if old == 'sweep':
                        m['p1_end'] = self.q_end.value()
                    if old == 'line':
                        m.update(dir_deg=self.q_mdir.value(), speed=self.q_mspeed.value())
                if shp != 'dot':
                    m['orient_deg'] = self.s_o.value()
                if m['type'] == 'sweep' and abs(m.get('p1_end', m['p1']) - m['p1']) < 1e-9:   # a visible default sweep
                    m['p1_end'] = m['p1'] + (1.0 if st['frame'] in ('arena', 'screen') else 30.0)
                S.apply_motion(st, self.sc['rig'])
            elif shp != 'dot':                                  # keyframes: the shape menu still sets the orientation
                ka = S.where_keys(st)[2]
                d = self.s_o.value() - m.get('orient_deg', 0.0)
                if abs(d) > 1e-9:
                    for k in st['path']:
                        k[ka] += d
                    m['orient_deg'] = self.s_o.value()
        self.fill_quick(st); self.fill_more(st)
        self.redraw_timer.start()

    def fill_table(self, st):
        cols = ['t'] + list(S.path_keys(st))
        long = len(st['path']) > MAX_TABLE_ROWS
        ts = [k['t'] for k in st['path']]
        self.e_tabnote.setText('%d samples (t = %g - %g s), e.g. from a CSV: showing the first %d, read only. '
                               'Load another CSV to change it.' % (len(ts), min(ts), max(ts), MAX_TABLE_ROWS) if long else '')
        self.e_tab.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers if long else QtWidgets.QAbstractItemView.AllEditTriggers)
        self.e_tab.blockSignals(True)
        self.e_tab.clear(); self.e_tab.setColumnCount(len(cols)); self.e_tab.setRowCount(min(len(st['path']), MAX_TABLE_ROWS))
        self.e_tab.setHorizontalHeaderLabels([PATH_LABELS[c] for c in cols])
        for r, k in enumerate(st['path'][:MAX_TABLE_ROWS]):
            for c, key in enumerate(cols):
                self.e_tab.setItem(r, c, QtWidgets.QTableWidgetItem('%g' % k[key]))
        self.e_tab.blockSignals(False)

    def read_stim(self):
        """"more" dialog edit -> stimulus."""
        st = self.cur()
        if st is None or self._busy: return
        st['name'] = self.e_name.text(); self.w_list.currentItem().setText(st['name'])
        self.d_more.setWindowTitle('More settings: %s' % st['name'])
        if st['shape'] == 'fish':
            st['body_length_cm'], st['anchor_frac'] = self.e_major.value(), self.e_anchor.value()
            st['body_width_cm'] = self.e_minor.value()
        elif st['shape'] == 'grating' and not S.is_drum(st):
            dk, lt = self.g_dark.value(), self.g_light.value()
            st['period_cm'], st['duty'] = dk + lt, dk / (dk + lt)
        elif st['shape'] == 'rdk' and S.is_drum(st):
            st.update(n_dots=self.r_n.value(), diameter_deg=self.r_d.value(), seed=self.r_seed.value())
        elif st['shape'] == 'rdk':
            st.update(major_cm=self.e_major.value(), minor_cm=self.e_minor.value(), n_dots=self.r_n.value(),
                      diameter_cm=self.r_d.value(), seed=self.r_seed.value())
        st['color'] = self.e_color.value(); st['distance_to'] = self.e_dto.currentText()
        try:
            st['on'] = parse_on(self.e_on.text()); self.e_on.setStyleSheet('')
        except ValueError:
            self.e_on.setStyleSheet('background:#fdd')
        self.fill_quick(st)
        self.redraw_timer.start()

    def keyframes_edited(self, st):
        """The keyframe table now defines the motion of a single object."""
        if st['shape'] in OBJECTS:
            m = st.setdefault('motion', S.motion_from_path(st))
            m['type'] = 'custom' if len(st['path']) > 1 else 'none'
            k1, k2, ka = S.where_keys(st)
            m.update(p1=st['path'][0][k1], p2=st['path'][0][k2], orient_deg=st['path'][0][ka])
        self.fill_quick(st)

    def change_frame(self):
        st = self.cur()
        if st is None or st['frame'] == self.e_frame.currentText(): return
        if {st['frame'], self.e_frame.currentText()} != {'fish', 'arena'}:
            self.statusBar().showMessage('%s stimuli cannot be converted to %s' % (st['frame'], self.e_frame.currentText()))
            self.e_frame.setCurrentText(st['frame']); return
        # convert the current position at each keyframe to the other frame (fixed pose / pose at that time)
        new = []
        for k in st['path']:
            c, ang, a, b = S.placement(st, k['t'])
            x0, y0, hd = S.fish_pose(self.sc, k['t']); r = np.radians(hd - 90)
            if st['frame'] == 'fish':
                X, Y = S.fish_to_arena((x0, y0, hd), c[0], c[1])
                new.append({'t': k['t'], 'x_cm': round(float(X), 4), 'y_cm': round(float(Y), 4), 'angle_deg': round(float(np.degrees(ang + r)), 2)})
            else:
                dx, dy = c[0] - x0, c[1] - y0
                X, Y = np.cos(-r) * dx - np.sin(-r) * dy, np.sin(-r) * dx + np.cos(-r) * dy
                az = np.degrees(np.arctan2(X, Y))
                new.append({'t': k['t'], 'azimuth_deg': round(float(az), 2), 'distance_cm': round(float(np.hypot(X, Y)), 4),
                            'orientation_deg': round(float(np.degrees(ang - r) - (90 - az)), 2)})
        st['frame'] = self.e_frame.currentText(); st['path'] = new
        if st['frame'] == 'fish': st['distance_to'] = 'center'
        if st['shape'] in OBJECTS:
            st['motion'] = S.motion_from_path(st)
        self.select_stim(self.w_list.currentRow()); self.redraw_timer.start()

    def read_path(self):
        st = self.cur()
        if st is None or self._busy or len(st['path']) > MAX_TABLE_ROWS: return
        cols = ['t'] + list(S.path_keys(st))
        try:
            st['path'] = [{c: float(self.e_tab.item(r, j).text()) for j, c in enumerate(cols)} for r in range(self.e_tab.rowCount())]
        except (ValueError, AttributeError):
            return
        self.keyframes_edited(st)
        self.redraw_timer.start()

    def load_path(self):
        st = self.cur()
        if st is None: return
        need = ', '.join(('t',) + tuple(S.path_keys(st)))
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Path CSV (%s)' % need, '', 'CSV (*.csv)')
        if not p: return
        try:
            S.load_path_csv(st, p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Path CSV', str(e)); return
        self.fill_table(st); self.keyframes_edited(st); self.redraw_timer.start()

    def import_fish(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Fish trajectories', '',
                                                     'Tracking (*.mat *.csv);;MATLAB (*.mat);;CSV (t, fish, x_cm, y_cm, heading_deg) (*.csv)')
        if not p: return
        if self.sc['rig']['type'] not in ('bottom', 'dish'):
            QtWidgets.QMessageBox.information(self, 'Import fish', 'Fish trajectories are arena x / y: switch the rig to '
                                              'bottom projection or the dish first.')
            return
        try:
            dlg = ImportFishDialog(self, p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Import fish', str(e)); return
        if dlg.exec_() != QtWidgets.QDialog.Accepted: return
        try:
            F = dlg.tracks()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Import fish', str(e)); return
        self.sc['stimuli'] = [s for s in self.sc['stimuli'] if not (s['shape'] == 'fish' and len(s['path']) == 1 and
                                                                   s['name'].startswith('fish ') and dlg.replace_still())]
        try:
            S.import_fish_tracks(self.sc, F, observer=dlg.observer(), **dlg.body())
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Import fish', str(e))
        self.load_into_widgets()

    def add_key(self):
        st = self.cur()
        if st is None or len(st['path']) > MAX_TABLE_ROWS: return
        k = dict(max(st['path'], key=lambda p: p['t'])); k['t'] = round(min(k['t'] + 1, self.sc['duration_s']), 3)
        st['path'].append(k); self.fill_table(st); self.keyframes_edited(st); self.redraw_timer.start()

    def del_key(self):
        st = self.cur()
        if st is None or len(st['path']) < 2 or len(st['path']) > MAX_TABLE_ROWS: return
        r = self.e_tab.currentRow()
        del st['path'][r if r >= 0 else -1]; self.fill_table(st); self.keyframes_edited(st); self.redraw_timer.start()

    # ------------------------------------------------------------------ time / drawing
    def set_slider(self):
        n = len(frame_times(self.sc))
        self.w_slider.blockSignals(True); self.w_slider.setRange(0, n - 1)
        self.w_slider.setValue(min(int(round(self.t * self.sc['fps'])), n - 1)); self.w_slider.blockSignals(False)

    def slide(self, i):
        self.t = i / self.sc['fps']; self.redraw()

    def toggle_play(self):
        if self.play_timer.isActive():
            self.play_timer.stop(); self.b_play.setText('Play')
            self.redraw()                                     # the paused frame at full resolution
        else:
            self._play0 = (time.perf_counter(), self.w_slider.value())
            self._ticks = []
            self.play_timer.start(max(15, int(1000 / self.sc['fps']))); self.b_play.setText('Pause')

    def step(self):
        """Playback. Every frame: the next frame each tick (slower than real time if drawing cannot keep up; the
        label shows the speed). Real time: frames that cannot be drawn in time are skipped, so the clock stays right."""
        n = self.w_slider.maximum() + 1
        if self.w_pmode.currentIndex() == 0:
            now = time.perf_counter()
            self._ticks = (self._ticks + [now])[-15:]
            i = self.w_slider.value() + 1
            self.w_slider.setValue(0 if i >= n else i)
            if len(self._ticks) > 5:
                sp = (len(self._ticks) - 1) / (self._ticks[-1] - self._ticks[0]) / self.sc['fps']
                if sp < 0.95:
                    self.w_tlab.setText(self.w_tlab.text() + '  (%.2gx speed)' % sp)
            return
        t0, i0 = self._play0
        i = i0 + int((time.perf_counter() - t0) * self.sc['fps'])
        if i >= n:
            self._play0, i = (time.perf_counter(), 0), 0
        if i != self.w_slider.value():
            self.w_slider.setValue(i)

    def redraw(self):
        try:
            playing = self.play_timer.isActive()               # while playing: coarser preview, so it keeps up
            fr = (self.play_renderer if playing else self.renderer).render(self.sc, self.t)
            src = self.video_source()
            if src is not None:
                fr['video'] = V.crop(self.sc, self.t, fr['pose'], src)
            st = self.cur()
            self.ff.draw(self.sc, fr, self.t, selected=st['name'] if st is not None else None)
            msg = self.statusBar().currentMessage()
            v = self.sc.get('video') or {}
            if fr['skipped']:
                self.statusBar().showMessage('not shown on this rig: ' + ', '.join(fr['skipped']))
            elif v.get('path') and src is None:
                self.statusBar().showMessage('camera movie not found (drawn without it): %s' % v['path'])
            elif msg.startswith('not shown') or msg.startswith('cannot render') or msg.startswith('camera movie not found'):
                self.statusBar().clearMessage()
        except Exception as e:
            self.statusBar().showMessage('cannot render: %s' % e)
        self.w_tlab.setText('t = %.2f s' % self.t)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ files
    def new(self):
        self.sc, self.path = S.default_scene(), None; self.load_into_widgets()

    def open(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open scene', '', 'Scene (*.json)')
        if not p: return
        old = self.sc, self.path
        try:
            self.sc, self.path = S.load_scene(p), p; self.load_into_widgets()
        except Exception as e:                              # keep the scene that was open
            self.sc, self.path = old; self.load_into_widgets()
            QtWidgets.QMessageBox.warning(self, 'Open scene', 'Cannot open %s:\n%s' % (p, e))

    def open_stimlog(self, p=None):
        """A rig's stimulus log (stimlog.py): observer trajectory + every drawn stimulus -> a new scene."""
        if not p:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open stimulus log', '', 'Stimulus log (*.csv)')
        if not p: return
        from .stimlog import load_stimlog
        try:
            sc = load_stimlog(p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Stimulus log', str(e)); return
        self.sc, self.path = sc, None
        self.load_into_widgets()
        notes = sc.get('log_notes') or []
        self.statusBar().showMessage('%s: %d stimuli, %.1f s%s' % (p.replace('\\', '/').split('/')[-1], len(sc['stimuli']),
                                                                  sc['duration_s'], ('; ' + '; '.join(notes)) if notes else ''))

    def _write_scene(self, p):
        try:
            S.save_scene(self.sc, p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Save scene', 'Cannot save %s:\n%s' % (p, e)); return False
        return True

    def save(self):
        if not self.path: return self.save_as()
        self._write_scene(self.path)

    def save_as(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save scene', self.sc.get('name', 'scene') + '.json', 'Scene (*.json)')
        if p and self._write_scene(p):
            self.path = p; self.setWindowTitle('retina_app - %s' % p)

    def export_mp4(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export video', self.sc.get('name', 'scene') + '.mp4', 'MP4 (*.mp4)')
        if not p: return
        dlg = QtWidgets.QProgressDialog('Rendering video...', 'Cancel', 0, 100, self); dlg.setWindowModality(QtCore.Qt.WindowModal)

        def prog(i, n):
            dlg.setMaximum(n); dlg.setValue(i); QtWidgets.QApplication.processEvents(); return not dlg.wasCanceled()
        dlg.setLabelText('Rendering video (%d parallel processes)...' % max(1, (os.cpu_count() or 2) - 2))
        dlg.show(); QtWidgets.QApplication.processEvents()
        try:
            export_mp4(self.sc, p, prog)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Export video', str(e))
        dlg.close()

    def export_pdf(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export frame', '%s_t%.2f.pdf' % (self.sc.get('name', 'scene'), self.t), 'PDF (*.pdf)')
        if not p: return
        try:
            export_pdf(self.sc, self.t, p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Export frame', 'Cannot export %s:\n%s' % (p, e))


class ImportFishDialog(QtWidgets.QDialog):
    """Options for importing fish tracks: for .mat files the x / y / heading matrices (n fish x t samples), frame rate
    and heading convention; for both formats the observer, the time window and the size of the stimulus fish."""

    def __init__(self, parent, path):
        super().__init__(parent)
        self.path, self.mat = path, path.lower().endswith('.mat')
        self.setWindowTitle('Import fish trajectories - %s' % os.path.basename(path))
        f = QtWidgets.QFormLayout(self)
        if self.mat:
            self.shapes = S.mat_matrices(path)
            if not self.shapes:
                raise ValueError('no numeric matrices in %s' % path)
            names = sorted(self.shapes)
            gx, gy, gh = S.guess_vars(names)
            self.v = {}
            for key, guess in (('x (cm from arena centre)', gx), ('y (cm from arena centre)', gy), ('heading', gh)):
                c = QtWidgets.QComboBox()
                for n in names:
                    c.addItem('%s  %s' % (n, 'x'.join(map(str, self.shapes[n]))), n)
                if guess: c.setCurrentIndex(names.index(guess))
                c.currentIndexChanged.connect(self.update_fish)
                self.v[key] = c; f.addRow(key, c)
            self.orient = QtWidgets.QComboBox(); self.orient.addItems(['rows = fish (n x t)', 'columns = fish (t x n)'])
            self.orient.currentIndexChanged.connect(self.update_fish); f.addRow('matrix layout', self.orient)
            self.file_fps = S.mat_fps(path)
            self.fps = dspin(0.01, 10000, 2, self.file_fps or 30, 1)
            f.addRow('frame rate (Hz)' + ('  [from the file]' if self.file_fps else '  [no fps variable: check]'), self.fps)
            self.conv = QtWidgets.QComboBox()
            for k, v in S.HEADING_CONVENTIONS.items(): self.conv.addItem(v, k)
            f.addRow('heading', self.conv)
            self.units = QtWidgets.QComboBox(); self.units.addItems(['auto', 'deg', 'rad']); f.addRow('heading units', self.units)
        else:
            self.ids = list(S.read_fish_csv(path))
        self.obs = QtWidgets.QComboBox(); f.addRow('observer', self.obs)
        self.t_start = dspin(0, 1e6, 2, 0, 1); self.t_len = dspin(0, 1e6, 2, 0, 1)
        f.addRow('start at (s in the file)', self.t_start); f.addRow('length (s; 0 = to the end)', self.t_len)
        self.L = dspin(0.05, 5, 3, 0.6, 0.05); self.W = dspin(0.005, 2, 3, 0.1, 0.01)
        self.anchor = dspin(0, 1, 3, S.FISH_CENTROID, 0.05)
        f.addRow('stimulus fish body length (cm)', self.L); f.addRow('max body width (cm)', self.W)
        f.addRow('x, y point on body (0 head - 1 tail; %.3f = centroid)' % S.FISH_CENTROID, self.anchor)
        self.repl = QtWidgets.QCheckBox('replace still fish added by hand'); self.repl.setChecked(True); f.addRow(self.repl)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)
        self.update_fish()

    def n_fish(self):
        if not self.mat:
            return self.ids
        sh = self.shapes[self.v['x (cm from arena centre)'].currentData()]
        return list(range(1, sh[0 if self.orient.currentIndex() == 0 else 1] + 1))

    def update_fish(self, *_):
        ids = self.n_fish()
        self.obs.clear()
        self.obs.addItems(['fish %s' % i for i in ids] + ['none (keep the current observer)'])

    def observer(self):
        ids = self.n_fish()
        i = self.obs.currentIndex()
        return ids[i] if i < len(ids) else None

    def body(self):
        return dict(body_length_cm=self.L.value(), body_width_cm=self.W.value(), anchor_frac=self.anchor.value())

    def replace_still(self):
        return self.repl.isChecked()

    def window(self, F):
        """Cut the tracks to [start, start + length] and start the scene's time at 0 there."""
        a, n = self.t_start.value(), self.t_len.value()
        if a <= 0 and n <= 0:
            return F
        b = a + n if n > 0 else np.inf
        out = {}
        for i, tr in F.items():
            t = np.asarray(tr['t'], float); m = (t >= a) & (t <= b)
            if m.sum() >= 2:
                out[i] = {k: (np.asarray(v, float)[m] - (a if k == 't' else 0)).tolist() for k, v in tr.items()}
        if not out:
            raise ValueError('no samples between %g and %g s' % (a, b))
        return out

    def tracks(self):
        if not self.mat:
            return self.window(S.read_fish_csv(self.path))
        v = [self.v[k].currentData() for k in ('x (cm from arena centre)', 'y (cm from arena centre)', 'heading')]
        return self.window(S.read_fish_mat(self.path, *v, fps=self.fps.value(), convention=self.conv.currentData(),
                                           units=self.units.currentText(), fish_in_rows=self.orient.currentIndex() == 0))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    install_error_dialog()
    try:
        w = Main(argv[0] if argv else None)
    except Exception as e:                                  # unreadable scene on the command line: start empty
        QtWidgets.QMessageBox.warning(None, 'Open scene', 'Cannot open %s:\n%s' % (argv[0], e))
        w = Main()
    w.show()
    return app.exec_()


def install_error_dialog():
    """Show unexpected errors in a dialog: PyQt5 otherwise ends the whole app on an exception in a slot."""
    import traceback

    def hook(typ, val, tb):
        traceback.print_exception(typ, val, tb)
        if QtWidgets.QApplication.instance() is not None:
            QtWidgets.QMessageBox.warning(None, 'retina_app', 'Unexpected error (the scene is still open; save it):\n%s: %s'
                                          % (typ.__name__, val))
    sys.excepthook = hook
