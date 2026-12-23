# Example data

Small real data sets for trying the app and for the tests. Each folder is self-contained (scene files refer to
their movies by relative path).

## group_21dpf: five 21 dpf larvae swimming freely (10 s)

From Harpaz et al. 2021, *Nature Communications* (free-swimming groups; group `5fish1d21AB`, 34-44 s of the
recording; full data set: https://doi.org/10.7910/DVN/POVJYS).

| File | What |
|---|---|
| `tracks_5fish_21dpf.mat` | `x_cm`, `y_cm`, `heading_deg`: 5 fish x 390 samples; `fps` = 39. Positions in cm from the arena centre, y up; heading in degrees clockwise from north (compass), from the body centroid toward the head. |
| `camera_5fish_21dpf.mp4` | The group camera movie for the same 10 s, cropped to the arena (12.6 cm water edge), 1008 x 1008 px, 39 fps. |
| `dish_5fish_21dpf.json` | Scene for the GUI: real-fish dish rig, fish 1 watches the other four, with the camera movie attached (its own body is drawn from the movie in the top view). |

Try it:

```
retina-app example_data/group_21dpf/dish_5fish_21dpf.json
```

or start from an empty scene and use **File > Import fish trajectories** on `tracks_5fish_21dpf.mat` (variables
`x_cm`, `y_cm`, `heading_deg`, frame rate from `fps`, heading "from north, clockwise").

Other examples in `examples/`: synthetic scenes (`*.json`), `three_fish.csv` / `three_fish_tracks.mat` (made-up
tracks) and `stimlog_example_trial.csv` (a stimulus log of one 82 s trial of a virtual-reality
experiment: the fish's trajectory and the two ellipses shown to it).
