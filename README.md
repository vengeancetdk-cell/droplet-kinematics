# Droplet Kinematics Tracker

OpenCV **absdiff + dual-gate** tracker for rolling/sliding droplets on glass vs paraffin (CLD880, Prof. Somnath Ghosh, Jan–May ’26).

Videos stay local (too large for Git). This repo is the **code + result tables** used for the CV.

![Title slide](docs/slides-01.png)

## What it does

- Turns 1080p / 30 fps droplet videos into mm-scale kinematics
- Adaptive background subtraction, morphology, distance/area gating (replaced MIL/CSRT)
- Calibrated on glass; compared paraffin vs glass terminal velocity and capillary number

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/batch_tracker.py   # needs local video folder
python src/aggregate_analysis.py
```

## Results in this repo

See `results/terminal_velocities.csv` (May paraffin/oil batch).

**CV bullets (from the May tracker, 58 videos)**

- Built an OpenCV absdiff + dual-gate tracker turning 58 droplet videos (1080p, 30 fps) into mm-scale kinematics.
- Replaced MIL/CSRT with adaptive background subtraction, morphology, and distance/area gating; calibrated on glass.
- Showed paraffin vs glass: Vt (4–500 mm/s) vs 30–160 mm/s, with capillary number up ~10 as pinning vanishes.

## Layout

```
src/batch_tracker.py          # May absdiff tracker
src/aggregate_analysis.py     # kinematics rollup
results/                      # CSV tables from the batch
docs/                         # calibration frame + slide preview
```

Raw MP4s are **not** in git. Keep them next to the tracker when you re-run.
