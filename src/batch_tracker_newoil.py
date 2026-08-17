"""
Droplet tracking pipeline -- New_oil batch (light paraffin, 5.0-5.9 uL).

Adapted from batch_tracker.py for the /Volumes/SeagateSSD/New_oil dataset:

  * Decimal volumes (5.1_1.MP4, 5_3.MP4, ...) -> output dirs like
    Batch_Outputs_NewOil/5.1uL/Attempt_1/.
  * Tracker tuned for tiny (R ~ 1 mm), fast droplets on a slick film.
  * Playback during the SPACE-to-pause step starts at 0.25x because the
    droplet only takes a few frames to cross the slide. While paused you
    can step frame-by-frame with A / D before confirming with ENTER.
  * Reuses calibration scale from scale_cache.txt by default (camera /
    optics unchanged from previous batches per user). Delete
    scale_cache_newoil.txt to recalibrate.

Workflow:
  1. python3 batch_tracker_newoil.py
  2. python3 aggregate_analysis_newoil.py
"""

import os
import re
import glob
import cv2
import numpy as np

import batch_tracker as bt


# ----------------------------- Configuration ---------------------------------
INPUT_DIR = "/Volumes/SeagateSSD/New_oil"
WORKSPACE_DIR = "/Users/dhruv/Downloads/CLD880"
OUTPUT_BASE = os.path.join(WORKSPACE_DIR, "Batch_Outputs_NewOil")
SCALE_CACHE_NEW = os.path.join(WORKSPACE_DIR, "scale_cache_newoil.txt")
SCALE_CACHE_OLD = os.path.join(WORKSPACE_DIR, "scale_cache.txt")  # reuse seed

# Push the shared core's constants to values that match THIS dataset.
# These are looked up by name inside batch_tracker functions at call time,
# so monkey-patching the module is enough.
bt.INPUT_DIR = INPUT_DIR
bt.OUTPUT_BASE = OUTPUT_BASE
bt.SCALE_CACHE = SCALE_CACHE_NEW

# Tracker tuning for small fast droplets on light paraffin
bt.DIFF_THRESHOLD = 16
bt.THRESHOLD_SWEEP = (24, 18, 14, 11, 8, 6, 4, 3)
bt.MIN_CONTOUR_AREA = 8           # ~1 mm radius drops occupy few px on this scale
bt.TELEPORT_LIMIT_PX = 320        # drops travel much further per frame
bt.TELEPORT_LIMIT_PX_RELAXED = 480
bt.AREA_TOL = (0.22, 4.0)         # film deformation is more dramatic
bt.AREA_CAP_FALLBACK = 8.0
bt.STALL_LIMIT = 50               # short slides -> bail sooner
bt.BG_AVG_FRAMES = 8
bt.BG_SAFETY_FACTOR = 0.6
bt.BG_UPDATE_ALPHA = 0.05
bt.UPWARD_TOLERANCE_PX = 80
bt.TOP_EDGE_WARN_PX = 90
bt.SHOW_DEBUG_MASK = True


# ----------------------------- Variable-speed playback ------------------------
# Replace the original play_until_space with one that defaults to 0.25x and
# allows live speed control + frame-stepping while paused.
PLAY_DELAYS_MS = [10, 20, 33, 66, 133, 200, 300, 500]   # 1=fastest, len-1=slowest
DEFAULT_DELAY_IDX = 4   # 133 ms ~ 0.25x at 30 fps

KEY_HINT = ("SPACE pause   ENTER confirm   A/D step (paused)   "
            "+/- speed   0=1x  4=0.25x   Q quit")


def _draw_hint(frame, hint, idx, delay_ms, frame_idx, paused):
    canvas = frame.copy()
    cv2.putText(canvas, hint, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (0, 255, 255), 2)
    cv2.putText(canvas, KEY_HINT, (15, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    speed_x = 33.0 / max(1, delay_ms)   # vs 30 fps real-time
    state = "PAUSED" if paused else "PLAY"
    cv2.putText(canvas,
                f"frame {frame_idx}  {state}  {speed_x:.2f}x  ({delay_ms} ms)",
                (15, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if not paused else (0, 165, 255), 2)
    return canvas


def play_until_space_slow(cap, win_name, hint):
    """
    Variable-speed scrub. SPACE = toggle pause. ENTER (on a paused frame)
    = confirm and return that frame. A/D = previous/next frame while paused.
    +/- = slower/faster. 0 / 4 = jump to 1x / 0.25x. Q = abort.
    """
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    paused = False
    delay_idx = DEFAULT_DELAY_IDX
    current_frame = None
    current_idx = -1

    def read_at(idx):
        idx = max(0, idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            return None, idx
        i = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        return fr, i

    # Prime the loop with the first frame.
    current_frame, current_idx = read_at(0)
    if current_frame is None:
        cv2.destroyWindow(win_name)
        return None, -1

    while True:
        delay_ms = PLAY_DELAYS_MS[delay_idx]
        cv2.imshow(win_name,
                   _draw_hint(current_frame, hint, delay_idx,
                              delay_ms, current_idx, paused))
        key = cv2.waitKey(delay_ms if not paused else 0) & 0xFF

        if key == ord("q"):
            cv2.destroyWindow(win_name)
            return None, -1
        if key == 13 or key == 10:   # ENTER -> confirm current frame
            cv2.destroyWindow(win_name)
            return current_frame.copy(), current_idx
        if key == ord(" "):
            paused = not paused
            continue
        if key in (ord("+"), ord("=")):
            delay_idx = max(0, delay_idx - 1)
            continue
        if key == ord("-"):
            delay_idx = min(len(PLAY_DELAYS_MS) - 1, delay_idx + 1)
            continue
        if key == ord("0"):
            delay_idx = 2   # 33ms -> 1x
            continue
        if key == ord("4"):
            delay_idx = 4   # 0.25x
            continue
        if paused and key in (ord("d"), ord("D")):
            nxt, ni = read_at(current_idx + 1)
            if nxt is not None:
                current_frame, current_idx = nxt, ni
            continue
        if paused and key in (ord("a"), ord("A")):
            prv, pi = read_at(current_idx - 1)
            if prv is not None:
                current_frame, current_idx = prv, pi
            continue

        if not paused:
            ok, fr = cap.read()
            if not ok:
                # End of stream -> pause on the last frame instead of dying.
                paused = True
                continue
            current_frame = fr
            current_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1


# Make process_video use the new playback helper without touching its body.
bt.play_until_space = play_until_space_slow


# ----------------------------- Calibration helpers ---------------------------
def seed_scale_cache_if_needed():
    if os.path.exists(SCALE_CACHE_NEW):
        return
    if os.path.exists(SCALE_CACHE_OLD):
        try:
            with open(SCALE_CACHE_OLD, "r") as f:
                v = f.read().strip()
            float(v)
            with open(SCALE_CACHE_NEW, "w") as f:
                f.write(v)
            print(f"[Calibration] Reused {SCALE_CACHE_OLD} -> {SCALE_CACHE_NEW} "
                  f"(scale = {v} mm/px). Delete it to recalibrate.")
        except (OSError, ValueError):
            pass


def load_scale():
    """
    Resolve the mm/px scale.

    Order:
      1. scale_cache_newoil.txt (auto-seeded from scale_cache.txt the first
         time, since the user reports the camera setup is unchanged).
      2. Calibration.MP4 inside INPUT_DIR (rare for this batch).
      3. Bail.
    """
    seed_scale_cache_if_needed()
    if os.path.exists(SCALE_CACHE_NEW):
        try:
            with open(SCALE_CACHE_NEW, "r") as f:
                scale = float(f.read().strip())
            print(f"[Cached] scale = {scale:.5f} mm/px  "
                  f"(delete {SCALE_CACHE_NEW} to recalibrate)")
            return scale
        except (OSError, ValueError):
            pass

    calib = os.path.join(INPUT_DIR, "Calibration.MP4")
    if os.path.exists(calib):
        scale = bt.get_calibration_scale(calib)
        if scale:
            with open(SCALE_CACHE_NEW, "w") as f:
                f.write(str(scale))
            return scale
        print("Calibration failed.")
        return None

    print(f"\nNo calibration cache and no Calibration.MP4 in {INPUT_DIR}.")
    print("Either drop a Calibration.MP4 there, or copy your previous "
          f"scale into {SCALE_CACHE_NEW}.")
    return None


# ----------------------------- Filename / queue ------------------------------
# Matches:    5_1.MP4, 5.1_1.MP4, 5.10_2.MP4   (case-insensitive)
VIDEO_PAT = re.compile(r"^(\d+(?:\.\d+)?)_(\d+)\.MP4$", re.IGNORECASE)


def _vol_label(vol_str):
    """Normalise '5' / '5.1' / '5.10' -> '5uL' / '5.1uL' / '5.1uL'."""
    try:
        n = float(vol_str)
    except ValueError:
        return f"{vol_str}uL"
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n))}uL"
    return f"{n:g}uL"


def build_queue():
    queue = []
    for v in sorted(glob.glob(os.path.join(INPUT_DIR, "*_*.MP4"))):
        b = os.path.basename(v)
        if b.startswith("._"):
            continue
        m = VIDEO_PAT.match(b)
        if not m:
            continue
        vol_str, attempt = m.group(1), int(m.group(2))
        out_dir = os.path.join(OUTPUT_BASE,
                               _vol_label(vol_str),
                               f"Attempt_{attempt}")
        if os.path.exists(os.path.join(out_dir, "tracking_data.csv")):
            print(f"Skip {b} (already processed)")
            continue
        queue.append((v, out_dir, vol_str, attempt))
    return queue


# ----------------------------- Main ------------------------------------------
def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"Input folder not found: {INPUT_DIR}")
        return
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    scale = load_scale()
    if not scale:
        return

    queue = build_queue()
    if not queue:
        print("Nothing to do.")
        return

    print(f"\n{len(queue)} videos to process from {INPUT_DIR}.\n")
    aborted = False
    for i, (v, od, vol_str, att) in enumerate(queue, 1):
        retry = 0
        while True:
            retry += 1
            tag = "" if retry == 1 else f"  (retry #{retry - 1})"
            print(f"\n[{i}/{len(queue)}]  {vol_str} uL, attempt {att}{tag}")
            bt.cleanup_partial_outputs(od)
            status = bt.process_video(v, od, scale)
            if status == bt.STATUS_REDO:
                print("Restarting this video...")
                continue
            if status == bt.STATUS_ABORT:
                aborted = True
                break
            break
        if aborted:
            print("Aborted. Already-processed videos are kept; rerun "
                  "the script to resume.")
            break

    print(f"\nAll done. Outputs in: {OUTPUT_BASE}")
    print("Now run: python3 "
          f"{os.path.join(WORKSPACE_DIR, 'aggregate_analysis_newoil.py')}")


if __name__ == "__main__":
    main()
