"""
Offline diagnostic for /Volumes/SeagateSSD/New_Analysis/58_3.MP4.

This version uses a *realistic* seed: a frame well after the pipette is gone
(~frame 350 / t=7s in 58_3) and finds the droplet inside the slide band
(the central vertical area of the frame). It then runs the same two-pass
tracker logic (with adaptive bg, motion-direction prior, capped fallback)
that the interactive batch_tracker.py uses, and dumps panels for review.
"""

import os
import csv
import cv2
import numpy as np

VIDEO = "/Volumes/SeagateSSD/New_Analysis/58_3.MP4"
OUT_DIR = "/Users/dhruv/Downloads/CLD880/diag_58_3"

# Tracker constants (mirror batch_tracker.py)
THRESHOLD_SWEEP = (28, 22, 18, 14, 11, 8, 6, 4)
MIN_CONTOUR_AREA = 30
AREA_TOL = (0.30, 3.5)
AREA_CAP_FALLBACK = 6.0
TELEPORT_LIMIT_PX = 220
TELEPORT_LIMIT_PX_RELAXED = 380
UPWARD_TOLERANCE_PX = 60
BG_AVG_FRAMES = 10
BG_UPDATE_ALPHA = 0.04
BG_UPDATE_BUFFER_PX = 50

# Where the slide is in the frame (vertical band) — visually estimated from
# the panels: the slide sits in the upper-middle of the 1080px frame.
SLIDE_Y_BAND = (220, 460)

N_PANELS = 16
DOWNSCALE = 0.5


def k_open():
    return cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def k_close():
    return cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


def build_bg(cap, end_idx, n=BG_AVG_FRAMES):
    end = max(1, end_idx)
    n = max(1, min(n, end))
    step = max(1, end // n)
    acc, count = None, 0
    for k in range(n):
        f = min(end - 1, k * step)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                             (5, 5), 0).astype(np.float32)
        acc = g if acc is None else acc + g
        count += 1
    return None if acc is None else (acc / count).astype(np.uint8)


def find_droplet_in_band(frame, bg, y_band, min_area=80):
    """Sweep thresholds; return the first contour whose centroid lies
    inside `y_band` (the slide region)."""
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    diff = cv2.absdiff(bg, g)
    for thr in THRESHOLD_SWEEP:
        _, m = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open())
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close())
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        # candidates inside band
        cands = []
        for c in cs:
            a = cv2.contourArea(c)
            if a < min_area:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if y_band[0] <= cy <= y_band[1]:
                cands.append((a, cx, cy, c))
        if cands:
            # Prefer the most "droplet-like": smallest blob (pipette ghost
            # would be huge), tie-break on centrality.
            cands.sort(key=lambda r: (r[0], abs(r[2] - sum(y_band) / 2)))
            a, cx, cy, c = cands[0]
            return {"area": a, "cx": cx, "cy": cy,
                    "contour": c, "thr": thr, "mask": m}
    return None


def annotate(frame, mask, picked, thr_used, label):
    overlay = frame.copy()
    if picked is not None:
        c = picked["contour"]
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.circle(overlay, (int(picked["cx"]), int(picked["cy"])), 6,
                   (0, 0, 255), -1)
        cv2.putText(overlay, f"a={picked['area']:.0f}",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(overlay, label, (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(overlay, f"thr={thr_used}", (15, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    # Draw the slide band on the original frame for context
    cv2.rectangle(frame, (0, SLIDE_Y_BAND[0]),
                  (frame.shape[1] - 1, SLIDE_Y_BAND[1]),
                  (0, 200, 200), 1)
    panel = cv2.hconcat([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), overlay])
    if DOWNSCALE != 1.0:
        h, w = panel.shape[:2]
        panel = cv2.resize(panel, (int(w * DOWNSCALE), int(h * DOWNSCALE)))
    return panel


def diff_and_pick(frame, bg, prev_xy, init_xy, init_area, thr_used):
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    d = cv2.absdiff(bg, g)
    _, m = cv2.threshold(d, thr_used, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open())
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close())
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    px, py = prev_xy
    init_cy = init_xy[1]

    # Pass 1: strict
    best, best_score = None, float("inf")
    for c in cs:
        a = cv2.contourArea(c)
        if a < MIN_CONTOUR_AREA or a < init_area * AREA_TOL[0] or a > init_area * AREA_TOL[1]:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        if cy < init_cy - UPWARD_TOLERANCE_PX:
            continue
        dist = float(np.hypot(cx - px, cy - py))
        if dist > TELEPORT_LIMIT_PX:
            continue
        ap = abs(a - init_area) / max(1.0, init_area)
        score = dist + 25.0 * ap
        if score < best_score:
            best_score = score
            best = {"area": a, "cx": cx, "cy": cy, "contour": c, "pass": 1}

    if best is None:
        for c in cs:
            a = cv2.contourArea(c)
            if a < MIN_CONTOUR_AREA or a > init_area * AREA_CAP_FALLBACK:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if cy < init_cy - UPWARD_TOLERANCE_PX:
                continue
            dist = float(np.hypot(cx - px, cy - py))
            if dist > TELEPORT_LIMIT_PX_RELAXED:
                continue
            if dist < best_score:
                best_score = dist
                best = {"area": a, "cx": cx, "cy": cy, "contour": c, "pass": 2}

    return m, cs, best


def main():
    if not os.path.exists(VIDEO):
        print(f"Missing {VIDEO}")
        return
    os.makedirs(OUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video: {total} frames @ {fps:.1f} fps, {width}x{height}")

    # Sweep forward looking for the first frame in which a small contour
    # (droplet-sized) sits inside the slide vertical band. We start the search
    # well past the pipette retraction (60% in), and we skip blobs touching
    # the frame edges (those are noise / glare).
    print(f"Scanning for droplet inside y={SLIDE_Y_BAND}...")
    seed_frame_idx = None
    seed_pick = None
    bg_for_seed = None
    edge_margin = 80  # px from frame edges to ignore
    for fnum in range(int(total * 0.60), total - 1, 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
        ret, frame = cap.read()
        if not ret:
            continue
        if bg_for_seed is None:
            # Build a clean bg from the first 20 frames once
            bg_for_seed = build_bg(cap, end_idx=20, n=10)
            if bg_for_seed is None:
                print("Cannot build bg.")
                return
            cv2.imwrite(os.path.join(OUT_DIR, "bg_initial.png"), bg_for_seed)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
            ret, frame = cap.read()
            if not ret:
                continue
        pick = find_droplet_in_band(frame, bg_for_seed, SLIDE_Y_BAND, min_area=120)
        if pick is not None and pick["area"] < 8000:
            cx, cy = pick["cx"], pick["cy"]
            if cx < edge_margin or cx > (frame.shape[1] - edge_margin):
                continue
            seed_frame_idx = fnum
            seed_pick = pick
            seed_frame = frame
            break
    if seed_pick is None:
        print("Could not find a droplet inside the slide band.")
        return

    print(f"Seed: frame {seed_frame_idx}  t={seed_frame_idx/fps:.2f}s  "
          f"area={seed_pick['area']:.0f}  "
          f"centroid=({seed_pick['cx']:.0f},{seed_pick['cy']:.0f})  "
          f"thr={seed_pick['thr']}")

    # Build a "realistic interactive" bg = average of pre-seed frames * 0.55
    safe_end = max(1, int(seed_frame_idx * 0.55))
    bg = build_bg(cap, end_idx=safe_end, n=BG_AVG_FRAMES)
    if bg is None:
        bg = bg_for_seed
    cv2.imwrite(os.path.join(OUT_DIR, "bg_used.png"), bg)

    init_area = seed_pick["area"]
    init_cx, init_cy = seed_pick["cx"], seed_pick["cy"]
    thr_used = seed_pick["thr"]

    # Track from seed to end
    cap.set(cv2.CAP_PROP_POS_FRAMES, seed_frame_idx)
    prev_cx, prev_cy = init_cx, init_cy
    last_dx, last_dy = 0.0, 0.0
    bg_float = bg.astype(np.float32)
    bg_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (BG_UPDATE_BUFFER_PX * 2 + 1, BG_UPDATE_BUFFER_PX * 2 + 1))

    csv_rows = []
    panel_idx = 0
    sample_frames = sorted(set(np.linspace(
        seed_frame_idx, total - 1, N_PANELS, dtype=int).tolist()))
    sample_set = set(int(s) for s in sample_frames)

    fnum = seed_frame_idx
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        bg_uint = bg_float.astype(np.uint8)
        m, cs, picked = diff_and_pick(
            frame, bg_uint,
            (prev_cx + last_dx, prev_cy + last_dy),
            (init_cx, init_cy), init_area, thr_used)

        if picked is not None:
            cx, cy = picked["cx"], picked["cy"]
            dx, dy = cx - prev_cx, cy - prev_cy
            last_dx = 0.6 * last_dx + 0.4 * dx
            last_dy = 0.6 * last_dy + 0.4 * dy
            prev_cx, prev_cy = cx, cy
            mask_d = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
            cv2.drawContours(mask_d, [picked["contour"]], -1, 255, -1)
            mask_d = cv2.dilate(mask_d, bg_kernel)
            upd = mask_d == 0
            g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                 (5, 5), 0).astype(np.float32)
            bg_float[upd] = (1 - BG_UPDATE_ALPHA) * bg_float[upd] + BG_UPDATE_ALPHA * g[upd]

        csv_rows.append({
            "frame": fnum,
            "time_s": fnum / fps,
            "found": int(picked is not None),
            "pass": picked["pass"] if picked else 0,
            "cx": picked["cx"] if picked else "",
            "cy": picked["cy"] if picked else "",
            "area": picked["area"] if picked else "",
            "n_contours": len(cs),
        })

        if fnum in sample_set:
            label = (f"f{fnum}  t={fnum/fps:.2f}s  "
                     f"pass={picked['pass'] if picked else 'NONE'}  "
                     f"cs={len(cs)}")
            panel = annotate(frame, m, picked, thr_used, label)
            cv2.imwrite(
                os.path.join(OUT_DIR, f"panel_{panel_idx:02d}_f{fnum:05d}.png"),
                panel)
            panel_idx += 1
        fnum += 1

    cap.release()

    with open(os.path.join(OUT_DIR, "track.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    found = sum(1 for r in csv_rows if r["found"])
    pass1 = sum(1 for r in csv_rows if r["pass"] == 1)
    pass2 = sum(1 for r in csv_rows if r["pass"] == 2)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(f"video: {VIDEO}\n")
        f.write(f"seed: frame={seed_frame_idx}  area={init_area:.0f}  "
                f"centroid=({init_cx:.0f},{init_cy:.0f})  thr={thr_used}\n")
        f.write(f"slide band y={SLIDE_Y_BAND}\n\n")
        f.write(f"frames processed: {len(csv_rows)}\n")
        f.write(f"found: {found}  pass1: {pass1}  pass2: {pass2}  "
                f"lost: {len(csv_rows) - found}\n")
    print(f"Tracked {found}/{len(csv_rows)} (pass1={pass1}, pass2={pass2}, "
          f"lost={len(csv_rows)-found}). Output -> {OUT_DIR}")


if __name__ == "__main__":
    main()
