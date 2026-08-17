"""
Droplet tracking pipeline.

For every <volume>_<attempt>.MP4 in INPUT_DIR:
  1. Calibrate once using Calibration.MP4 (cached on disk).
  2. You play the video and press SPACE when the droplet first becomes visible.
  3. You drag a tight box around the droplet on the paused frame.
  4. Tracker runs an absolute-difference background subtraction tracker
     against an averaged pre-droplet background, with morphology + dual
     gating (distance + area similarity), live preview window.
  5. Saves CSV + tracked_output.mp4 + per-video plots into
     /Users/dhruv/Downloads/CLD880/Batch_Outputs/<vol>uL/Attempt_<n>/.

After this completes, run aggregate_analysis.py for the cross-video plots.
"""

import cv2
import numpy as np
import os
import glob
import csv
import re
import matplotlib
matplotlib.use("Agg")  # save plots without needing a GUI backend
import matplotlib.pyplot as plt


# ----------------------------- Configuration ---------------------------------
INPUT_DIR = "/Volumes/SeagateSSD/New_Analysis"
WORKSPACE_DIR = "/Users/dhruv/Downloads/CLD880"
OUTPUT_BASE = os.path.join(WORKSPACE_DIR, "Batch_Outputs")
SCALE_CACHE = os.path.join(WORKSPACE_DIR, "scale_cache.txt")
SLIDE_LENGTH_MM = 75.0       # 7.5 cm slide used during calibration

# Tracker tuning (defaults; auto-adapted per video by the lock-in step)
DIFF_THRESHOLD = 22          # absdiff -> binary mask threshold (0-255), starting guess
THRESHOLD_SWEEP = (28, 22, 18, 14, 11, 8, 6, 4)  # tried in order during lock-in
MIN_CONTOUR_AREA = 30        # px^2; reject pure noise blobs
TELEPORT_LIMIT_PX = 220      # max distance from previous centroid per frame
TELEPORT_LIMIT_PX_RELAXED = 380  # used by fallback when strict filter fails
AREA_TOL = (0.30, 3.5)       # contour area / locked droplet area must lie in this range
AREA_CAP_FALLBACK = 6.0      # pass-2 fallback rejects contours bigger than this * init_area
STALL_LIMIT = 75             # consecutive lost frames before we stop early
BG_AVG_FRAMES = 10           # # of early frames averaged into background
BG_SAFETY_FACTOR = 0.55      # only sample bg from frames [0, start_idx*this] to avoid the droplet's appearance
BG_UPDATE_ALPHA = 0.04       # running-avg learning rate for adaptive background
BG_UPDATE_BUFFER_PX = 50     # protect this many pixels around the droplet from bg update
UPWARD_TOLERANCE_PX = 60     # how far above the start the droplet is allowed to be
TOP_EDGE_WARN_PX = 90        # warn if locked centroid is within this many px of the frame top (likely pipette)
SHOW_DEBUG_MASK = True       # tile mask alongside the live preview

# Status codes returned by process_video()
STATUS_KEPT = "KEPT"
STATUS_REDO = "REDO"
STATUS_SKIPPED = "SKIPPED"
STATUS_ABORT = "ABORT"


# ----------------------------- Helpers ---------------------------------------
def smooth_data(data, window=5):
    if len(data) < window:
        return np.asarray(data)
    return np.convolve(data, np.ones(window) / window, mode="valid")


def play_until_space(cap, win_name, hint):
    """Play frames; SPACE = pause + return (frame, frame_idx). Q = abort."""
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    paused, idx = None, -1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        i = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        disp = frame.copy()
        cv2.putText(disp, hint, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2)
        cv2.putText(disp, f"Frame {i}", (15, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        cv2.imshow(win_name, disp)
        key = cv2.waitKey(25) & 0xFF
        if key == ord(" "):
            paused, idx = frame.copy(), i
            break
        if key == ord("q"):
            break
    cv2.destroyWindow(win_name)
    return paused, idx


# ----------------------------- Calibration -----------------------------------
def get_calibration_scale(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    print("\n=== CALIBRATION ===")
    print(f"Playing {os.path.basename(video_path)}.")
    print("Press SPACE on a frame where the ruler is clearly visible.")
    print("Press Q to abort.\n")

    frame, _ = play_until_space(
        cap, "Calibration video",
        "SPACE: pause on a clear ruler frame")
    cap.release()
    if frame is None:
        return None

    points = []
    canvas = frame.copy()
    win = "Calibration: click 2 points 75 mm apart  (q=done, r=reset)"

    def click(event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)
            if len(points) == 2:
                cv2.line(canvas, points[0], points[1], (255, 0, 0), 2)
            cv2.imshow(win, canvas)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, canvas)
    cv2.setMouseCallback(win, click)
    print(f"Click two points {SLIDE_LENGTH_MM:.0f} mm apart on the ruler.")
    print("'q' = done,  'r' = reset.\n")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q") and len(points) >= 2:
            break
        if key == ord("r"):
            points.clear()
            canvas = frame.copy()
            cv2.imshow(win, canvas)
    cv2.destroyWindow(win)

    if len(points) < 2:
        return None
    dx = points[0][0] - points[1][0]
    dy = points[0][1] - points[1][1]
    px = float(np.hypot(dx, dy))
    if px < 1:
        return None
    scale = SLIDE_LENGTH_MM / px
    print(f"Calibration: {px:.1f} px = {SLIDE_LENGTH_MM:.1f} mm "
          f"-> scale = {scale:.5f} mm/px")
    return scale


# ----------------------------- Background ------------------------------------
def build_background(cap, start_idx, n_avg=BG_AVG_FRAMES,
                    safety=BG_SAFETY_FACTOR):
    """
    Average up to n_avg early frames into a clean grayscale background,
    sampled only from [0, start_idx*safety] so we never accidentally include
    a frame where the droplet is already on the slide.
    """
    end_idx = max(1, int(start_idx * safety))
    n = max(1, min(n_avg, end_idx))
    step = max(1, end_idx // n)

    acc = None
    count = 0
    for k in range(n):
        f = min(end_idx - 1, k * step)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        acc = gray if acc is None else acc + gray
        count += 1
    if acc is None:
        return None
    return (acc / count).astype(np.uint8)


def verify_lock(start_frame, locked, bbox):
    """
    Show the result of lock-in to the user before tracking begins.
    Performs sanity checks (failed lock, near top edge -> pipette) and asks
    the user to confirm.

    Returns one of: 'proceed', 'redo', 'skip'.
    """
    canvas = start_frame.copy()
    H = canvas.shape[0]
    bx, by, bw, bh = [int(v) for v in bbox]
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (255, 255, 0), 1)

    warnings = []
    if locked is None:
        warnings.append("LOCK-IN FAILED: no droplet contour found in your bbox.")
    else:
        area, cx, cy, thr, contour = locked
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.circle(canvas, (int(cx), int(cy)), 7, (0, 0, 255), -1)
        cv2.putText(canvas,
                    f"locked: area={area:.0f} px^2  thr={thr}",
                    (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (0, 255, 0), 2)

        if cy < TOP_EDGE_WARN_PX:
            warnings.append(
                f"WARNING: locked centroid is only {int(cy)} px from top edge "
                "- likely the pipette tip, not the droplet.")
        if area < 25:
            warnings.append(
                f"WARNING: locked area is tiny ({area:.0f} px^2) - probably noise.")
        if cy > H - 60:
            warnings.append(
                f"WARNING: locked centroid is near the bottom edge "
                "- droplet may have already left the slide.")

    color = (0, 0, 255) if warnings else (0, 255, 0)
    for i, w_msg in enumerate(warnings):
        cv2.putText(canvas, w_msg, (15, 80 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    base_y = 80 + len(warnings) * 30 + 20
    instructions = [
        "ENTER / Y = looks good, start tracking",
        "R         = redo (re-pause + re-draw box for this video)",
        "S         = skip this video",
    ]
    for i, line in enumerate(instructions):
        cv2.putText(canvas, line, (15, base_y + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    win = "Verify lock-in (ENTER ok, R redo, S skip)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, canvas)

    decision = "redo"
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10, ord("y"), ord("Y")):
            decision = "proceed"
            break
        if key in (ord("r"), ord("R")):
            decision = "redo"
            break
        if key in (ord("s"), ord("S")):
            decision = "skip"
            break
    cv2.destroyWindow(win)
    return decision


def confirm_result(data, output_dir):
    """Show a tiny summary plot after tracking and ask keep/redo/skip."""
    if not data:
        return "redo"
    H, W = 320, 720
    canvas = np.full((H, W, 3), 30, dtype=np.uint8)
    n = len(data)
    disp = np.array([d["Displacement"] for d in data])
    times = np.array([d["Time (s)"] for d in data])
    duration = times[-1] - times[0] if len(times) > 1 else 0
    max_disp = float(disp.max()) if len(disp) else 0
    final_disp = float(disp[-1]) if len(disp) else 0

    # mini displacement plot
    if n > 1:
        x_pix = np.linspace(40, W - 40, n).astype(int)
        y_pix = (H - 60 - (disp / max(1e-6, disp.max())) * (H - 120)).astype(int)
        for i in range(1, n):
            cv2.line(canvas, (x_pix[i - 1], y_pix[i - 1]),
                     (x_pix[i], y_pix[i]), (0, 255, 0), 2)
        cv2.rectangle(canvas, (40, 60), (W - 40, H - 60), (60, 60, 60), 1)

    cv2.putText(canvas, f"Tracked: {n} frames  ({duration:.2f} s)",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(canvas, f"Final disp: {final_disp:.2f} mm   max: {max_disp:.2f} mm",
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(canvas, "K / ENTER = keep   |   R = redo   |   S = skip & discard",
                (15, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    win = f"Tracking complete - keep result? ({os.path.basename(output_dir)})"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, canvas)
    decision = "keep"
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10, ord("k"), ord("K")):
            decision = "keep"
            break
        if key in (ord("r"), ord("R")):
            decision = "redo"
            break
        if key in (ord("s"), ord("S")):
            decision = "skip"
            break
    cv2.destroyWindow(win)
    return decision


def cleanup_partial_outputs(output_dir):
    """Remove any partial files from a previous attempt at this video."""
    for name in ("tracking_data.csv", "tracked_output.mp4",
                 "trajectory.png", "velocity_vs_time.png",
                 "displacement_vs_time.png"):
        p = os.path.join(output_dir, name)
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def lock_droplet(start_frame, bg, bbox, k_open, k_close):
    """
    On the user's chosen start frame, find the real droplet contour inside
    (or close to) their bbox by sweeping the threshold from strict to lenient.
    Returns (area, cx, cy, threshold, contour) or None.
    This is what anchors the tracker -- the actual contour size & centroid,
    NOT the rectangular bbox the user drew.
    """
    bx, by, bw, bh = [int(v) for v in bbox]
    bbox_cx, bbox_cy = bx + bw / 2.0, by + bh / 2.0
    search_radius = max(bw, bh) * 0.9

    gray = cv2.cvtColor(start_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    diff = cv2.absdiff(bg, gray)

    for thr in THRESHOLD_SWEEP:
        _, mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_score = float("inf")
        for c in contours:
            area = cv2.contourArea(c)
            if area < 15:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            d = float(np.hypot(cx - bbox_cx, cy - bbox_cy))
            if d > search_radius:
                continue
            # prefer closer-to-bbox-center; lightly penalise tiny specks
            score = d - 0.05 * np.sqrt(area)
            if score < best_score:
                best_score = score
                best = (area, cx, cy, c)
        if best is not None:
            area, cx, cy, contour = best
            return area, cx, cy, thr, contour
    return None


# ----------------------------- Plotting --------------------------------------
def generate_plots(data, output_dir):
    if not data:
        return
    x = np.array([d["X"] for d in data])
    y = np.array([d["Y"] for d in data])
    t = np.array([d["Time (s)"] for d in data])
    v = np.array([d["Velocity"] for d in data])
    s = np.array([d["Displacement"] for d in data])

    win = max(3, min(11, len(data) // 12))
    if win % 2 == 0:
        win += 1
    if len(t) >= win:
        ts = t[win - 1:]
        xs, ys, vs, ss = (smooth_data(arr, win) for arr in (x, y, v, s))
    else:
        ts, xs, ys, vs, ss = t, x, y, v, s

    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, color="blue", linewidth=1.5)
    plt.title("Droplet Trajectory")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "trajectory.png"), dpi=120)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(ts, vs, color="red", linewidth=1.5)
    plt.title("Velocity vs. Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (mm/s)")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "velocity_vs_time.png"), dpi=120)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(ts, ss, color="green", linewidth=1.5)
    plt.title("Displacement vs. Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Displacement (mm)")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "displacement_vs_time.png"), dpi=120)
    plt.close()


# ----------------------------- Per-video tracking ----------------------------
def process_video(video_path, output_dir, scale):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = os.path.basename(video_path)

    print(f"\n=== {name}  |  {total_frames} frames @ {fps:.1f} fps  "
          f"|  {width}x{height} ===")
    print("Step 1: play, SPACE when droplet just appears  (Q to skip).")

    start_frame, start_idx = play_until_space(
        cap, f"Step 1/2 - {name}",
        "SPACE: pause when droplet just enters the slide")
    if start_frame is None:
        print("Skipped.")
        cap.release()
        return STATUS_SKIPPED
    if start_idx < 1:
        start_idx = 1

    print("Step 2: drag a tight box around the droplet, ENTER to confirm.")
    bbox = cv2.selectROI(
        f"Step 2/2 - drag box around droplet - {name}",
        start_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    if bbox[2] == 0 or bbox[3] == 0:
        print("ROI cancelled. Skipped.")
        cap.release()
        return STATUS_SKIPPED

    bbox_cx = bbox[0] + bbox[2] / 2.0
    bbox_cy = bbox[1] + bbox[3] / 2.0
    bbox_area = float(bbox[2] * bbox[3])

    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    print(f"Building background from up to {BG_AVG_FRAMES} early frames "
          f"(safety window = {int(start_idx * BG_SAFETY_FACTOR)} frames)...")
    bg = build_background(cap, start_idx, BG_AVG_FRAMES)
    if bg is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, b0 = cap.read()
        if not ret:
            print("Could not read any frames. Skipping.")
            cap.release()
            return STATUS_SKIPPED
        bg = cv2.GaussianBlur(cv2.cvtColor(b0, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    # ---- Lock onto the actual droplet contour (size + centroid + threshold)
    locked = lock_droplet(start_frame, bg, bbox, k_open, k_close)

    # ---- Sanity check + user confirmation
    decision = verify_lock(start_frame, locked, bbox)
    if decision == "redo":
        print("User asked to redo this video.")
        cap.release()
        return STATUS_REDO
    if decision == "skip":
        print("User skipped this video.")
        cap.release()
        return STATUS_SKIPPED

    if locked is None:
        print("Proceeding without lock-in (user override). Tracking may be noisy.")
        init_area = bbox_area * 0.5
        init_cx, init_cy = bbox_cx, bbox_cy
        diff_threshold = DIFF_THRESHOLD
    else:
        init_area, init_cx, init_cy, diff_threshold, _ = locked
        print(f"Locked: contour area = {init_area:.0f} px^2, "
              f"centroid = ({init_cx:.0f}, {init_cy:.0f}), "
              f"threshold = {diff_threshold}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        os.path.join(output_dir, "tracked_output.mp4"),
        fourcc, fps, (width, height))

    data = []
    prev_cx, prev_cy = init_cx, init_cy
    prev_cx_mm = prev_cy_mm = None
    prev_t = None
    start_pos_mm = None
    lost_streak = 0
    frame_num = start_idx

    # Motion prediction: smoothed last frame-to-frame delta in pixels.
    last_dx, last_dy = 0.0, 0.0

    # Adaptive background: float copy that we update everywhere outside the droplet.
    bg_float = bg.astype(np.float32)
    bg_buffer_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (BG_UPDATE_BUFFER_PX * 2 + 1, BG_UPDATE_BUFFER_PX * 2 + 1))

    user_action = None
    cv2.namedWindow("Tracking (Q abort  R redo  S skip)", cv2.WINDOW_NORMAL)
    if SHOW_DEBUG_MASK:
        cv2.namedWindow("Mask (debug)", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t_sec = frame_num / fps

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        bg_uint = bg_float.astype(np.uint8)
        diff = cv2.absdiff(bg_uint, gray)
        _, mask = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Predict where the droplet should be this frame
        pred_cx = prev_cx + last_dx
        pred_cy = prev_cy + last_dy

        # Pass 1: strict (area + distance gates + motion direction prior)
        best = None
        best_score = float("inf")
        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_CONTOUR_AREA:
                continue
            if area < init_area * AREA_TOL[0] or area > init_area * AREA_TOL[1]:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            # Reject anything significantly above the starting position
            # (the droplet only moves DOWN the slide -> the pipette ghost is up there).
            if cy < init_cy - UPWARD_TOLERANCE_PX:
                continue
            d = float(np.hypot(cx - pred_cx, cy - pred_cy))
            if d > TELEPORT_LIMIT_PX:
                continue
            area_pen = abs(area - init_area) / max(1.0, init_area)
            score = d + 25.0 * area_pen
            if score < best_score:
                best_score = score
                best = (c, cx, cy, area)

        # Pass 2 (fallback): drop the strict area gate, but cap area to reject
        # the pipette ghost, keep direction prior, widen distance gate.
        if best is None:
            for c in contours:
                area = cv2.contourArea(c)
                if area < MIN_CONTOUR_AREA:
                    continue
                if area > init_area * AREA_CAP_FALLBACK:
                    continue
                M = cv2.moments(c)
                if M["m00"] == 0:
                    continue
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                if cy < init_cy - UPWARD_TOLERANCE_PX:
                    continue
                d = float(np.hypot(cx - pred_cx, cy - pred_cy))
                if d > TELEPORT_LIMIT_PX_RELAXED:
                    continue
                if d < best_score:
                    best_score = d
                    best = (c, cx, cy, area)

        success = best is not None
        if success:
            c, cx, cy, area = best
            x, y, w, h = cv2.boundingRect(c)

            cx_mm = cx * scale
            cy_mm = cy * scale
            if start_pos_mm is None:
                start_pos_mm = (cx_mm, cy_mm)
            disp = float(np.hypot(cx_mm - start_pos_mm[0],
                                  cy_mm - start_pos_mm[1]))

            v = 0.0
            if prev_t is not None and prev_cx_mm is not None:
                dt = t_sec - prev_t
                if dt > 0:
                    v = float(np.hypot(cx_mm - prev_cx_mm,
                                       cy_mm - prev_cy_mm)) / dt

            data.append({
                "Frame": frame_num,
                "Time (s)": t_sec,
                "X": cx_mm,
                "Y": cy_mm,
                "Velocity": v,
                "Displacement": disp,
            })

            # Smooth motion delta (used for next-frame prediction)
            dx = cx - prev_cx
            dy = cy - prev_cy
            last_dx = 0.6 * last_dx + 0.4 * dx
            last_dy = 0.6 * last_dy + 0.4 * dy

            prev_cx, prev_cy = cx, cy
            prev_cx_mm, prev_cy_mm = cx_mm, cy_mm
            prev_t = t_sec
            lost_streak = 0

            # Adapt the background everywhere outside a buffer around the
            # detected droplet. Over a few seconds this absorbs the pipette
            # ghost (or any other static element that changed mid-video).
            droplet_mask = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(droplet_mask, [c], -1, 255, thickness=cv2.FILLED)
            droplet_mask = cv2.dilate(droplet_mask, bg_buffer_kernel)
            update_region = droplet_mask == 0
            bg_float[update_region] = (
                (1.0 - BG_UPDATE_ALPHA) * bg_float[update_region]
                + BG_UPDATE_ALPHA * gray[update_region].astype(np.float32)
            )

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.putText(frame,
                        f"d={disp:.1f} mm  v={v:.1f} mm/s",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
        else:
            lost_streak += 1
            cv2.putText(frame, f"LOST ({lost_streak})",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        out.write(frame)
        cv2.putText(frame,
                    "Q=abort all  R=redo this video  S=skip this video",
                    (15, height - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)
        cv2.imshow("Tracking (Q abort  R redo  S skip)", frame)
        if SHOW_DEBUG_MASK:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if success:
                c, cx, cy, _ = best
                bx, by, bw, bh = cv2.boundingRect(c)
                cv2.rectangle(mask_bgr, (bx, by), (bx + bw, by + bh),
                              (0, 255, 0), 2)
            cv2.putText(mask_bgr, f"thr={diff_threshold}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
            cv2.imshow("Mask (debug)", mask_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\nAborted by user.")
            user_action = "abort"
            break
        if key in (ord("r"), ord("R")):
            print("\nRedo requested mid-track.")
            user_action = "redo"
            break
        if key in (ord("s"), ord("S")):
            print("\nSkip requested mid-track.")
            user_action = "skip"
            break

        progress = frame_num / max(1, total_frames)
        bar_len = 40
        filled = int(bar_len * progress)
        bar = "=" * filled + "-" * (bar_len - filled)
        print(f"\r[{bar}] {progress:5.1%}  "
              f"frame {frame_num}/{total_frames}  "
              f"pts={len(data)} lost={lost_streak}",
              end="", flush=True)

        frame_num += 1
        if lost_streak >= STALL_LIMIT and len(data) > 5:
            print("\nDroplet appears to have left the slide. Stopping early.")
            break

    print()
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Honour mid-track user actions immediately
    if user_action == "abort":
        cleanup_partial_outputs(output_dir)
        return STATUS_ABORT
    if user_action == "redo":
        cleanup_partial_outputs(output_dir)
        return STATUS_REDO
    if user_action == "skip":
        cleanup_partial_outputs(output_dir)
        return STATUS_SKIPPED

    if not data:
        print("No tracking points captured.")
        cleanup_partial_outputs(output_dir)
        return STATUS_REDO

    # Show summary, ask user to keep / redo / skip
    final = confirm_result(data, output_dir)
    if final == "redo":
        print("User asked to redo this video.")
        cleanup_partial_outputs(output_dir)
        return STATUS_REDO
    if final == "skip":
        print("User discarded this video.")
        cleanup_partial_outputs(output_dir)
        return STATUS_SKIPPED

    csv_path = os.path.join(output_dir, "tracking_data.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)

    generate_plots(data, output_dir)
    print(f"Saved {len(data)} tracked points -> {output_dir}")
    return STATUS_KEPT


# ----------------------------- Main ------------------------------------------
def main():
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    calib_video = os.path.join(INPUT_DIR, "Calibration.MP4")
    if os.path.exists(SCALE_CACHE):
        with open(SCALE_CACHE, "r") as f:
            scale = float(f.read().strip())
        print(f"[Cached] scale = {scale:.5f} mm/px  "
              f"(delete {SCALE_CACHE} to recalibrate)")
    elif os.path.exists(calib_video):
        scale = get_calibration_scale(calib_video)
        if not scale:
            print("Calibration failed. Aborting.")
            return
        with open(SCALE_CACHE, "w") as f:
            f.write(str(scale))
    else:
        print(f"No calibration video at {calib_video}. Aborting.")
        return

    pat = re.compile(r"^(\d+)_(\d+)\.MP4$", re.IGNORECASE)
    queue = []
    for v in sorted(glob.glob(os.path.join(INPUT_DIR, "*_*.MP4"))):
        b = os.path.basename(v)
        if b.startswith("._"):       # macOS resource forks on exFAT
            continue
        m = pat.match(b)
        if not m:
            continue
        vol, attempt = int(m.group(1)), int(m.group(2))
        out_dir = os.path.join(OUTPUT_BASE, f"{vol}uL", f"Attempt_{attempt}")
        if os.path.exists(os.path.join(out_dir, "tracking_data.csv")):
            print(f"Skip {b} (already processed)")
            continue
        queue.append((v, out_dir, vol, attempt))

    if not queue:
        print("Nothing to do.")
        return

    print(f"\n{len(queue)} videos to process.\n")
    aborted = False
    for i, (v, od, vol, att) in enumerate(queue, 1):
        attempt_num = 0
        while True:
            attempt_num += 1
            tag = "" if attempt_num == 1 else f"  (retry #{attempt_num - 1})"
            print(f"\n[{i}/{len(queue)}]  {vol} uL, attempt {att}{tag}")
            cleanup_partial_outputs(od)
            status = process_video(v, od, scale)
            if status == STATUS_REDO:
                print("Restarting this video...")
                continue
            if status == STATUS_ABORT:
                aborted = True
                break
            break  # KEPT or SKIPPED -> move on
        if aborted:
            print("Aborted. Already-processed videos are kept; rerun "
                  "the script to resume.")
            break

    print(f"\nAll done. Outputs in: {OUTPUT_BASE}")
    print(f"Now run: python3 {os.path.join(WORKSPACE_DIR, 'aggregate_analysis.py')}")


if __name__ == "__main__":
    main()
