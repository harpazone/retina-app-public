# retina_app: technical notes

Details behind the short guide in `README.md`: models, conventions, file formats and tests.

## Status
| | |
|---|---|
| rigs | bottom projection (flat screen under the fish, straight rays); bowl (59 mm acrylic hemisphere, refraction at the wall optional, projector not modelled); cylinder wall (fish inside, default r = 2 cm); flat side screen (distance and direction set by the user); real fish in a dish (free swimming: neighbours as 3D bodies, surface reflections, Snell window; `arena3d.py`) |
| stimuli | ellipses, dots, bars and fish silhouettes with keyframed paths or trajectories, on/off intervals, grey level: fish-locked or arena-fixed (bottom), on the bowl / cylinder / screen surface (wall rigs); full-screen black/white gratings (period, speed, direction = path angle) on every rig; random-dot kinematograms (moving dots, apparent motion only) on every rig |
| export | MP4 (rendered in parallel, one process per CPU thread minus 2; the ray trace is reused across frames while the fish is still) and PDF of the current frame |
| observing fish | fixed pose, or a trajectory CSV (`t, x_cm, y_cm, heading_deg`); optional camera movie of the fish: its own body drawn in the top view, and optionally the head-up movie as a separate panel (`video.py`) |
| experiments | stimulus logs written by the rig script (`stimlog.py`): observer + every drawn stimulus, bottom rig |
| eyes | 7 dpf = the reference retina model (`tests/reference_retina_projection.py`); 14 / 21 dpf presets are placeholders (same values) |

## Using the GUI
`retina-app [scene.json]` (or `python -m retina_app [scene.json]`). The window is the picture with a bar of controls above it and play / time
under it:
* **Line 1:** rig, fish age, view (retina or visual field); **Advanced** (rig geometry, observing fish's eyes,
  position and trajectory, camera video, view and resolution, scene name and fps); **Export** (MP4, PDF frame,
  save scene).
* **Line 2:** the stimulus being edited, **+ add** (object, grating, moving dots, fish), duplicate, remove, and
  **more** (that stimulus' advanced settings: name, locked to, grey, on / off times, keyframe table, ...).
* **Lines 3-4:** only the essential settings of the selected stimulus:

| Stimulus | On the bar | Under "more" |
|---|---|---|
| Object | type (dot / ellipse / bar); dot size or "shape" (width, height, orientation); where (azimuth + distance from the fish, x / y in the arena, or the position on the wall); motion: still, sweep (to, start, duration), straight line (direction, speed, start, duration) or keyframes | grey, distance measured to edge / centre, locked to, on / off times, keyframe table, path CSV |
| Grating | direction, speed, stripe width | dark and light stripe widths separately, dark grey, locked to, on / off times |
| Moving dots | direction, speed, coherence, update rate, lifetime (ms) | number of dots, dot diameter, field size, dot grey, seed, on / off times |
| Fish | load tracks (observer, time window, body size are chosen when loading) | body length, width, tracked body point, grey, path |

Switching the rig keeps the stimuli: each one that does not fit the new rig moves to that rig's default place with
the same type, size, timing and motion settings (gratings and moving dots keep their direction; floor rightward =
wall rightward), and each stimulus remembers its settings per rig, so switching back restores it as it was.
On the bowl, the panel right of the eyes shows the bowl from above, flattened (distance from the centre = distance
from the bottom along the bowl, rim at the edge, heading up), with what is drawn on it, the fish and its eye axes.

Sizes are in cm with the visual angle next to them (at the object's distance; gratings at the screen distance, on
the bottom rig straight below the eye). Sweep and straight line write the keyframe table; editing the table switches
the motion to "keyframes". Directions: fish-locked 0 = forward, 90 = right; arena ccw from arena +x; walls 0 = right, 90 = up (seen from
inside); bowl as the walls, on the wall ahead of the fish at the start (0 = left to right, 90 = up toward the rim).

## How the image is made
For every pixel of an eye's disc the app takes the view direction, follows the ray to the screen, and colours the
pixel with whatever is drawn there (background, a stimulus, or "no screen" in light blue for rays above the horizon
or beyond the arena). The disc is an azimuthal-equidistant map around the eye axis: distance from the centre is
proportional to the angle from the eye axis; the edge is half the eye's field (81.5 deg). Dotted rings: 30 and 60
deg from the axis; dashed line: horizon. By default the disc shows the retina: the image flipped in both axes as the
lens does, dorsal retina up, nasal retina toward the middle of the figure, so a stimulus below the fish (bottom
projection) lands on the dorsal retina. Set View to "visual field" to see the visual field instead (dorsal field up).
Under each disc: retinal area of each stimulus (um^2) = solid angle x eye radius^2.

Checked against independent reference models:
* `python tests/validate_against_model.py`: bottom rig vs `tests/reference_retina_projection.py` (stimulus centres within 1e-5 cm
  of `ellipse_on_screen`, retinal areas within 2.5% of `retina()`; 1.97% at worst).
* `python tests/validate_bowl.py`: bowl rig vs `tests/reference_bowl_geometry.py` (eye positions and hit points on the outer
  surface identical to within 1e-9 cm, about 1e-15 cm in practice, for centred, off-axis and rotated fish).
* `python tests/validate_walls.py`: cylinder and flat screen vs closed-form geometry (a small dot where an eye axis
  meets the wall lands on the disc centre; its area matches pi r^2 cos(theta) / D^2 within 3% (2.2% at worst), with or without
  refraction).
* `python tests/smoke_gui.py` (with `QT_QPA_PLATFORM=offscreen`): GUI walk-through.

## Bowl rig
Water-filled acrylic hemisphere, opening up (default 5.9 cm outer diameter, 0.1 cm wall). Bowl frame: sphere centre
at the origin, rim plane z = 0, +z up; x / y as the arena frame. Each pixel's ray goes eye -> water -> inner surface
-> (refraction water / acrylic, if on) -> outer surface, where the image is; rays leaving above the rim see no
screen. The eye sits `eye_height` above the inner floor directly below it: a head-fixed fish is a fixed pose, a
free-swimming fish a trajectory (the eyes follow the curved floor). Same model as `tests/reference_bowl_geometry.py`,
without the projector (no light-coverage test, no intensity).

## Cylinder and flat-screen rigs
Both have a flat floor at z = 0 that is not a screen, and the image on the outer surface of a 0.1 cm acrylic wall
(ray: eye -> water -> inner surface -> refraction water / acrylic, if on -> outer surface). The eye sits
`eye_height` above the floor; for these rigs the default is mid height of the 10 cm wall (5 cm), so the screen fills
the view equally above and below the horizon. Rays that reach the floor before the wall, pass above the wall / screen top, or miss
the screen see no screen. The water surface is not modelled (water is taken to fill the rig up to the wall top).
* Cylinder (`cylinder`): vertical axis at the arena origin, inner radius 2 cm, height 10 cm by default (taller than
  the fish's upward view). Stimuli: `cyl_az_deg` around the axis (ccw from +x; 90 = ahead of a fish at the centre
  with heading 90), `height_cm` above the floor, `angle_deg` (0 = horizontal long axis, 90 = vertical); sizes along
  the surface.
* Flat screen (`screen`): a vertical wall whose water-side surface is `screen_distance_cm` from the arena centre in
  the direction `screen_az_deg` (90 = in front of a fish at the centre with heading 90); 20 cm wide and 10 cm high
  by default. Stimuli: `screen_x_cm` along the screen from its centre (+ = right as seen from the water),
  `height_cm`, `angle_deg`. Move the fish (pose) or the screen distance to change the viewing distance.
Examples: `examples/cylinder_center.json`, `examples/flat_screen.json` (`python examples/make_wall_examples.py`).

## Fish stimuli and trajectories
* `+ fish` adds a top-view larval silhouette (body length, default 0.6 cm; grey level). Its long axis follows the
  path's angle (= heading). "path point on body" says where the path point sits: 0 = head, 0.359 = the
  silhouette's centroid (default, the point the tracking in Harpaz et al. 2021 reports), 1 = tail.
* **Load path CSV** (under the keyframe table) replaces one stimulus' path with a CSV: `t` plus the frame's keys,
  e.g. `t, x_cm, y_cm, heading_deg` for an arena-fixed fish (`heading_deg` is read as `angle_deg`).
* **File > Import fish trajectories (CSV)** reads several fish at once, long format
  `t, fish, x_cm, y_cm, heading_deg` (arena cm, heading deg ccw from +x; `fish` a number; rows with NaN are dropped,
  as for .mat files). Choose which fish is the observer (or keep
  the current one) and optionally a time window; every other fish becomes an arena-fixed fish stimulus. Bottom and dish rigs.
* **MATLAB tracking files (.mat)**, same menu: x, y and heading as n fish x t samples matrices (or t x n), x / y in
  cm from the arena centre. The dialog lists the file's matrices (x / y / heading guessed from their names), takes
  the frame rate from a scalar variable `fps` in the file (add it when saving: `save(f, 'x', 'y', 'heading', 'fps')`)
  or asks for it, and asks for the heading convention (from north = +y clockwise, the default; from north counter-clockwise;
  from east counter-clockwise), units (auto: radians if every value of every fish is within +-2 pi), the observer and the size of
  the stimulus fish. Samples with NaN in x, y or heading are dropped and the fish is interpolated across the gap.
  -v7.3 (HDF5) files are read with h5py. Example: `examples/three_fish_tracks.mat` (fish 2 has a 0.5 s gap).
* Body size: length (default 0.6 cm) and maximum width (default 0.1 cm, at the eyes) set the silhouette. Projected
  stimuli are flat on the screen, so a top-view fish has no height.
* **Observer from a trajectory:** its tracked x, y is taken as the centroid (`fish.track_point_frac`, default 0.359 of
  the body length behind the snout); the eyes are placed ahead of it, at 0.08 body lengths behind the snout
  (`EYE_FRAC`), along the heading. The observer's body length / width (set on import) only set that offset and the
  silhouette in the top view.
* Paths longer than 200 samples are shown read-only in the table.
* Angles are unwrapped before interpolation, so a heading going 359 -> 1 turns by 2 deg.

## Stimulus logs: what a rig script drew (`retina_app/stimlog.py`)
A rig script can log what it draws, and the app replays the log.
`stimlog.py` needs only the Python standard library: copy it next to an `experiment.py` (or import it) and, in the
frame loop:

```python
from stimlog import StimLog
log = StimLog(path, rig='bottom', arena_diameter_cm=9.5, units='arena_radius',   # or units='cm'
              angle_convention='east_ccw',            # or 'north_cw' (compass)
              observer_point='eyes',                  # tracked point: 'eyes', 'centroid' or a fraction of body length
              observer_body_length_cm=0.55, experiment='...', fish='...', trial=0)
# every frame:
log.observer(t, fish_x, fish_y, fish_heading)
log.stim(t, 'left ellipse', 'ellipse', x, y, long_axis_deg, major, minor, visible=shown)
log.stim(t, 'neighbour 3', 'fish', x, y, heading, body_length, body_width)      # also 'dot' (major = diameter), 'bar'
log.close()
```

One CSV per trial: a `#` line with the settings as JSON, then rows `t, id, shape, x, y, angle_deg, major, minor,
color, visible`. Positions are stimulus centres on the bottom screen (arena centre = 0). Hidden stretches are
`visible = 0` rows or simply rows that are not written. Any trajectory works: closed-loop ellipses, replayed
neighbours, dots.
File > Open stimulus log (Ctrl+L) turns a log into a scene: the observer follows its logged trajectory and every id
becomes an arena-frame stimulus with its logged path and on/off intervals (sizes: median per id). Save it as a scene
JSON or export MP4 / PDF as usual. Bottom rig only.
Example log (one 82 s virtual-reality trial): `examples/stimlog_example_trial.csv`. `python tests/validate_stimlog.py` checks that a loaded log renders
exactly what was logged (synthetic log with cm / arena radii, compass angles, gaps; and the example log).

## Random-dot kinematogram ("+ moving dots", shape `rdk`)

n_dots dots (default 1000, 0.5 mm) in a field (length x width, long side along the motion direction), centred on
the path point; on the bottom rig fish-locked or arena-fixed, on the wall rigs on the surface (default: the whole
cylinder / screen). Direction of motion: the "direction" field (fish-locked: 0 forward, 90 right; arena: ccw from
+x; walls: as seen from the water side, 0 right, 90 up; bowl: like the walls, for the fish at the centre facing the
wall ahead of it at the start: 0 = left to right across that wall, 90 = up it toward the rim; the pattern moves
across the bottom of the bowl).
Bowl gratings default to bars around the fish: stripes of fixed angular width (deg) as seen from the fish's head,
rotating at speed deg/s around an axis through the head, fixed to the fish's heading at the start: yaw (vertical
axis, + = bars ahead move left to right: vertical bars sweeping across both eyes, like an OMR drum), pitch (left-
right axis, + = bars below move forward) or roll (front-back axis, + = bars below move left to right). The "bars"
menu switches back to the flat sheet wrapped onto the bowl (direction / cm as above).
Moving dots on the bowl work the same way by default ("dots: around the fish"): every dot is a disc of fixed
angular size (diameter_deg, default 3 deg) seen from the head, the dots are spread evenly over all directions, and
signal dots rotate around the chosen axis at speed deg/s (coherence, noise dots, update rate and lifetime as on
the other rigs). Internally the dot field is angle around the axis (360 deg) x (180/pi) sin(latitude), an equal-
area map, so noise-dot steps are slightly stretched near the axis' poles.
The GUI also says what a floor or bowl direction is for the fish at its current heading (e.g. "for the fish now:
90 deg right").
- Update rate (Hz): how often the dots are redrawn; they stay still in between, so all motion is apparent. Step
  size = speed / update rate.
- Fixed roles with a limited lifetime: each dot is a signal dot or a noise dot for its whole life, then reappears at
  a random place with a new role (as in limited-lifetime kinematograms, e.g. Watamaniuk & Sekuler; noise types as
  compared by Scase, Braddick & Raymond 1996 and Pilly & Seitz 2009).
- Coherence: the exact fraction of signal dots at every update (roles of reborn dots are drawn to keep it exact).
  Signal dots reappear one step further along the motion direction at each update.
- Noise dots ("noise dots" field, scene key `noise`): `direction` (default) = the same step in their own random
  direction for their whole life; `walk` = the same step in a new random direction each update; `replot` = a random
  place each update (the classic flickering noise).
- Lifetime (ms): how long every dot lives = N updates (N-1 jumps), then it reappears elsewhere. Default 200 ms
  (6 updates at 30 Hz). 0 = no limit (dots never reappear). Starting ages are spread over the lifetime, so the same
  share of dots (n / N) reappears at every update. Short lifetimes flicker; long lifetimes give continuous motion.
- Curved screens: on the cylinder the field is laid on the wall unrolled (arc length x height), which is exact: dots
  are true circles of the set diameter on the wall, evenly spread, moving at the set speed. On the bowl the field is
  centred at the bottom by default and covers the whole bowl; each dot is an exact disc on the sphere, but the dot
  positions come from a flat field laid on the sphere around its centre (azimuthal-equidistant), so near the rim the
  dots are up to ~1.6x denser and paths not through the centre curve.
- Dots wrap around the field edges. The sequence is a fixed function of the seed (seeded per update), simulated
  from t = 0 with cached checkpoints, so any frame can be drawn on its own (scrubbing, parallel export; the first
  frame 10 min in takes ~2 s). Pixels are matched to dots exactly (nearest-dot search; 1000 dots ~0.1 s per frame at
  the live resolution). `tests/validate_rdk.py` checks the exact coherence, fixed roles, steps of signal and noise dots, lifetimes, random access and the mask.

## Conventions
* Fish frame: origin midway between the eyes on the screen plane, +y ahead, +x right, +z up; cm.
* Arena frame: arena centre at (0, 0); fish heading = facing direction, deg counter-clockwise from +x (90 = +y).
* Fish-locked stimuli: azimuth (0 ahead, + right, - left), distance (to the nearest edge, the default, or to
  the centre), orientation (long axis vs the radial line: 0 radial, 90 tangential).
  To convert from the `ellipse_on_screen` convention of `tests/reference_retina_projection.py`:
  azimuth = -azimuth_ref, orientation = orientation_ref - azimuth_ref.
* Arena-fixed stimuli: x, y (cm), angle of the long axis (deg ccw from +x).
* Bowl stimuli: position around the bowl axis (deg ccw from +x; 90 = where a fish with heading 90 faces), height
  above the bowl's lowest outer point (cm; rim = outer radius), angle of the long axis on the surface (0 along the
  rim, 90 toward the rim). Sizes are lengths along the surface.
* Eye height: above the screen (bottom) or above the bowl floor below the eye (bowl).

## Scene file (JSON)
```json
{"name": "...", "duration_s": 8.2, "fps": 30,
 "rig": {"type": "bottom", "arena_diameter_cm": 9.5, "background": 1.0},
 "fish": {"age": "7 dpf", "eye": {"eye_radius_um": 450, "eye_height_cm": 0.3, "eye_separation_cm": 0.12,
          "eye_axis_forward_deg": 26.5, "eye_field_deg": 163},
          "pose": {"x_cm": 0, "y_cm": 0, "heading_deg": 90}, "trajectory": null},
 "view": {"retina_orientation": true, "pixels": 241, "topview_halfwidth_cm": 1.5},
 "stimuli": [{"name": "nasal 5deg", "shape": "ellipse", "frame": "fish", "major_cm": 0.275, "minor_cm": 0.0786,
              "color": 0.0, "distance_to": "edge", "on": [[2.8, 5.4]],
              "path": [{"t": 2.8, "azimuth_deg": -40, "distance_cm": 0.9, "orientation_deg": 90},
                       {"t": 5.4, "azimuth_deg": -70, "distance_cm": 0.9, "orientation_deg": 90}]}]}
```
`examples/make_examples.py` shows how to generate a scene from code
(e.g. stimuli that move in bout-like steps).

## Files
| file | what |
|---|---|
| `retina_app/eyes.py` | age presets, eye position / axis, pixel view directions and solid angles |
| `retina_app/rigs.py` | ray -> screen intersection per rig |
| `retina_app/scene.py` | scene JSON, stimulus placement over time, trajectories |
| `retina_app/render.py` | renderer, figure layout, MP4 / PDF export |
| `retina_app/gui.py` | the GUI |
| `retina_app/video.py` | camera movie of the observer: head-up crop, body overlay |
| `retina_app/arena3d.py` | real fish in a dish: 3D bodies, floor, wall and water surface; ray tracer and fast renderer |
| `retina_app/stimlog.py` | stimulus logs: write from a rig script, read into a scene |
| `tests/run_all.py` | runs every test below that needs no external data |
| `tests/validate_rdk.py` | random-dot kinematogram: step fraction, lifetime, dots still between updates, exact mask, speed |
| `tests/validate_dish_video.py` | dish rig vs arena3d; video crop placement / rotation / timing on synthetic movies |
| `tests/validate_against_model.py` | comparison with the reference retina model (`tests/reference_retina_projection.py`) |
| `tests/validate_bowl.py` | comparison with the reference bowl ray tracer (`tests/reference_bowl_geometry.py`) |
| `tests/validate_walls.py` | cylinder and flat screen vs closed-form geometry |
| `tests/smoke_gui.py` | GUI walk-through |
| `tests/export_gui_parallel.py` | MP4 export through the GUI, parallel vs one process |
| `tests/validate_stimlog.py` | stimulus log -> scene renders exactly what was logged |
| `tests/validate_example_data.py` | the bundled example data, end to end |
| `tests/validate_inputs.py` | awkward inputs: UTF-8 and broken scenes, missing camera movie, CSV gaps / byte-order mark, heading units, failed file actions in the GUI |

## Real fish in the dish (arena model, `retina_app/arena3d.py`)

What a free-swimming fish sees of real neighbours in the dish. In the GUI: rig "real fish in a dish"; fish stimuli
(e.g. from File > Import fish trajectories) become 3D bodies along straight midlines from their position and heading;
other shapes are not shown on this rig. The GUI shows dish geometry, swimming depth, greys and reflections as rig
settings. To build such a scene from your own tracks and camera movie, see the README; example:
`example_data/group_21dpf/dish_5fish_21dpf.json` (10 s of group 5fish1d21AB).

### Camera movie panel (any rig)
"Camera video of this fish" in the GUI (scene key `video`): a movie of the observer, shown head-up beside the top
view only if "also show the movie as a separate panel" is ticked (off by default: the top view already shows the
fish's own body from the movie, drawn instead of the generic silhouette). Two
kinds: a whole-arena movie (give the arena centre pixel and the scale; the crop is cut around the fish) or a movie
already centred on the fish (e.g. a region-of-interest movie; the centre is the eyes or the tracked point). Movie frame =
round((t + offset) x fps); set the fps by hand when the file header is wrong (some cameras store a nominal rate, not the real one).
Exports read the movie in order in the main process and render frames in parallel.

### Model details

- Dish: flat sandblasted floor + curved wall (quarter circle, radius 1 cm, rising from the floor to vertical);
  water 0.8 cm deep; the tracked arena edge (12.6 cm) is the water edge, so the floor is ~10.6 cm across.
- Neighbours are 3D bodies: a smooth tube of elliptical cross-section along a straight midline from each fish's
  position and heading, width from the fish's top-view silhouette, height from an approximate side-view profile of the opaque larval body
  (`HEIGHT_S` / `HEIGHT_H`: 12% of body length at the trunk, tapering to 1.5% at the tail tip; the nearly
  transparent fin fold and caudal fin are left out). Body centres 0.6 cm above the floor (0.2 cm under
  the surface), raised where the wall makes the water shallow.
- Each eye ray takes the nearest of: a fish (dark), the floor / wall (bright, matte), the surface. Within the
  48.6 deg Snell window it sees the room above (dark: walls, cameras; brighter toward the window's edge for indirect
  room light); beyond it the surface is a mirror (floor, wall and fish reflected).
- Observer eyes: placed from its tracked position and heading, at its body-centre height.
- World frame = the camera's top view (image y flipped to point up; the camera looks down, not mirrored).
- Two renderers with the same output: `render_eyes_fast` (used by the app; forward projection of each body piece's
  outline, ~4x faster) and `render_eyes` (ray tracer, the reference). Compared on 40 real frames x 5 observers of
  the same group: 99.99% of pixels identical, fish areas within 0.7% (median), 5.3% (worst).
