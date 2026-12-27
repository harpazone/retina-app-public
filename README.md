# retina_app

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25642488.svg)](https://doi.org/10.5281/zenodo.25642488)

See what a visual stimulus looks like on the retina of a larval zebrafish.

Describe a rig, a fish and the stimuli, and the app shows, frame by frame, the image on each eye next to a top
view of the scene. Export the result as a movie (MP4) or a single frame (PDF).

![The app showing what one 21 dpf larva sees of four tank mates: the image on each retina, and a top view of the dish](docs/images/screenshot.png)

*The bundled example: five 21 dpf larvae swimming freely. Left and middle: the image on each retina of fish 1;
right: the top view, with fish 1 (green) drawn from the camera movie. The 21 dpf eye settings are, for now,
the 7 dpf values (see Good to know).*

## Install

Works on macOS, Windows and Linux. Needs Python 3.9 or newer ([python.org](https://www.python.org/downloads/)).
On Windows, `py --list` shows which versions you have.

1. Get the code: `git clone https://github.com/harpazone/retina-app-public.git`, or **Code > Download ZIP** on
   GitHub and unzip it.
2. Open a terminal in the folder you just cloned or unzipped and make a Python environment for the app:

   | macOS / Linux | Windows |
   |---|---|
   | `python3 -m venv .venv` | `py -m venv .venv` |
   | `source .venv/bin/activate` | `.venv\Scripts\activate` |

3. Install the app:

   ```
   pip install .
   ```

   If pip stops with `File 'setup.py' not found`, the environment's Python or pip is too old. Check with
   `python --version` (3.9 or newer is needed). On Windows, `py -3.11 -m venv .venv` makes the environment with a
   given version. If Python is new enough, run `python -m pip install --upgrade pip` and try again.

Next time, only the activate line is needed before starting the app.

Using conda instead? `conda create -n retina-app python=3.11`, `conda activate retina-app`, then `pip install .`

Only want the app, without the example files? `pip install git+https://github.com/harpazone/retina-app-public.git`

## Try it

From the app's folder, with the environment active:

```
retina-app                                                  # empty scene
retina-app example_data/group_21dpf/dish_5fish_21dpf.json   # five real 21 dpf larvae, with camera movie
retina-app examples/arc_two_sizes_inward_left.json          # two ellipses on a bottom screen
retina-app examples/bowl_head_fixed.json                    # bowl rig
retina-app examples/omr_bottom.json                         # OMR grating on a bottom screen
retina-app examples/omr_screen.json                         # OMR grating on a screen in front of the fish
retina-app examples/rdk_bottom.json                         # moving dots (RDK) on a bottom screen
retina-app examples/omr_replay_dots.json                    # a real closed-loop trial replayed, with camera
```

`python -m retina_app` works too, in place of `retina-app`.

To check an installation: `python tests/run_all.py` (a few minutes; the last test exports a movie).

## What it can do

| | |
|---|---|
| Rigs | bottom projection, bowl, cylinder, flat side screen, real fish in a dish (free swimming) |
| Stimuli | dots, ellipses, bars, fish, moving gratings, moving dots (random-dot kinematograms) |
| Motion | still, sweeps, straight lines, keyframed paths, or tracked trajectories |
| Fish | fixed or moving along a trajectory; optional camera movie of the fish |
| Output | live preview, MP4 movies (rendered in parallel), PDF frames |

### Example movies

![Movie: what fish 1 of the bundled five-fish example sees of the other four as they swim, on each retina and in a top view](docs/images/dish_5fish.gif)

*Six seconds of the bundled five-fish example: as the larvae swim, their images move across both retinas of fish 1.
Open it with `retina-app example_data/group_21dpf/dish_5fish_21dpf.json`.*

![Movie: a grating moving left to right on a flat screen in front of the fish, and its image on both retinas](docs/images/omr_screen.gif)

*Optomotor response (OMR) stimulus on a flat screen 2 cm in front of the fish: black and white stripes (period
0.75 cm) moving left to right at 1 Hz. Left and middle: the image on each retina; right: the top view and the screen
as the fish faces it. Open it with `retina-app examples/omr_screen.json`.*

![Movie: a real fish swimming in a closed-loop experiment, replayed with moving dots under it, and the image on both retinas as it bouts](docs/images/omr_replay_dots.gif)

*A real trial replayed: a fish swimming freely in a 9.2 cm dish during a closed-loop optomotor experiment, with the
pattern under it centred on the fish and turned with a low-pass filtered copy of its heading every frame, as the rig
logged it. Here the projected grating is replaced by moving dots (1 mm, all moving to the fish's left at 0.59 cm/s).
During each bout the fish turns faster than the pattern, so the image swings across both retinas and then settles;
around 7 s a brief tracking flip makes the pattern spin once. Right: the camera close-up of the fish, head up. The
scene file holds the logged path and pattern keyframes and points to the camera clip next to it; opening it and
exporting gives this movie. Eye settings: 7 dpf. Open it with `retina-app examples/omr_replay_dots.json`.*

All three clips were exported with Export > Export MP4 and shortened to small GIFs so they play here; the app itself
writes full-resolution MP4s.

## Using the app

* **Top row:** choose the rig, the fish's age and the view (retina or visual field). **Advanced** holds rig
  geometry, eye settings and the fish's position; **Export** saves movies, frames and scenes.
* **Second row:** pick a stimulus, **+ add** a new one, or open **more** for its extra settings.
* **Below that:** the few settings that matter for the selected stimulus (size, position, direction, speed...).
* **Bottom:** play and the time slider.

Scenes are saved as JSON files that others can open.

## Your own fish: tracks and camera movie

See what one of your fish saw of the others, from your own tracking and camera movie. To see what a finished scene
looks like first, open `example_data/group_21dpf/dish_5fish_21dpf.json`.

**1. Prepare the tracks.** The app needs, for every fish and every frame, x and y **in cm from the arena centre,
y pointing up**, and the fish's **heading in degrees**. Most trackers give pixels from the top-left corner of the
image, so convert first:

```
x_cm = (x_px - centre_x_px) / pixels_per_cm
y_cm = (centre_y_px - y_px) / pixels_per_cm        # image rows run down, the app's y runs up
```

If your tracker gives no heading, take it from the centroid toward the head (or from the direction of swimming).
Save the tracks in one of two formats:

* **MATLAB `.mat`**: matrices of x, y and heading, one row per fish (or one column per fish), plus a variable
  `fps`. Heading can be in any of three conventions; you choose which on import. Example:
  `example_data/group_21dpf/tracks_5fish_21dpf.mat`.
* **CSV**: columns `t, fish, x_cm, y_cm, heading_deg` (one row per fish per frame, `t` in seconds). Here the heading
  must be **counter-clockwise from east (+x)**. Example: `examples/three_fish.csv`.

**2. Import them.** File > Import fish trajectories. Pick the **observer** (the fish whose eyes you look through)
and, if you like, a time window. Every other fish becomes a stimulus.

**3. Choose the rig.** In the top row, set Rig to **real fish in a dish** to see the other fish as 3D bodies, with
reflections from the water surface. Under Advanced > Rig geometry, set the water edge radius, the water depth and the swimming depth.

**4. Add the camera movie (optional).** Advanced > Camera video > Load video, then:

| Setting | What to enter |
|---|---|
| movie type | **whole arena in view** for an ordinary top-view movie |
| movie fps | the camera's frame rate (check it: some files store the wrong value) |
| movie time at scene t = 0 | when in the movie your tracks start, in seconds |
| pixels per cm, arena centre x / y | the same numbers you used to convert the tracks |
| image rows run down | ticked, for an ordinary movie |

If the movie and the tracks line up, the observer's body from the movie sits exactly on its tracked position in the
top view. If it doesn't, check these numbers first.

**5. Export.** Export > Export MP4 writes the movie of both retinas next to the top view. Save the scene (File >
Save as) to reopen it or share it.

**Running experiments?** A rig script can log what it draws with `retina_app/stimlog.py`; File > Open stimulus log
replays it.

## Good to know

* Eye geometry comes from a 7 dpf retina model (`tests/reference_retina_projection.py`). The 14 and 21 dpf settings are placeholders with the same
  values.
* The retina view is flipped like the real image on the retina (dorsal retina up). Switch View to "visual field"
  to see the scene the right way up.
* Details on the models, conventions and file formats: [docs/technical_notes.md](docs/technical_notes.md).

## Citation

If you use retina_app, please cite it: Harpaz R., Nguyen M. N., Engert F. *retina_app: see what a visual stimulus
looks like on the retina of a larval zebrafish* (software). Zenodo. https://doi.org/10.5281/zenodo.25642488

This DOI always points to the newest version; each release also has its own DOI, listed on the Zenodo page.
GitHub's **Cite this repository** button (right side of the repo page) gives the citation in APA and BibTeX.

The example data are from Harpaz R., Nguyen M. N., Bahl A., Engert F. (2021). Precise visuomotor transformations
underlying collective behavior in larval zebrafish. *Nature Communications* 12, 6578.
https://doi.org/10.1038/s41467-021-26748-0

## License

MIT (see [LICENSE](LICENSE)).
