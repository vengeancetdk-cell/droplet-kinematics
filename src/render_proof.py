"""
Render full-resolution annotated frames + a trajectory plot from
diag_58_3/track.csv and the source video, so we can visually verify
that the tracker is actually on the droplet, not on a ghost.
"""
import os
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VIDEO = "/Volumes/SeagateSSD/New_Analysis/58_3.MP4"
CSV_PATH = "/Users/dhruv/Downloads/CLD880/diag_58_3/track.csv"
OUT_DIR = "/Users/dhruv/Downloads/CLD880/diag_58_3"

rows = []
with open(CSV_PATH) as f:
    for r in csv.DictReader(f):
        if r["found"] != "1":
            continue
        rows.append({
            "frame": int(r["frame"]),
            "t": float(r["time_s"]),
            "cx": float(r["cx"]),
            "cy": float(r["cy"]),
            "area": float(r["area"]) if r["area"] else 0,
        })
print(f"Loaded {len(rows)} tracked points")

# Pick 6 frames spread across the trajectory
N = 6
sample_idx = np.linspace(0, len(rows) - 1, N, dtype=int)
samples = [rows[i] for i in sample_idx]

cap = cv2.VideoCapture(VIDEO)

# Plot trajectory over the seed frame (full resolution)
cap.set(cv2.CAP_PROP_POS_FRAMES, rows[0]["frame"])
ret, seed_img = cap.read()
overlay = seed_img.copy()
pts = np.array([[int(r["cx"]), int(r["cy"])] for r in rows], dtype=np.int32)
cv2.polylines(overlay, [pts], False, (0, 255, 255), 2)
for r in samples:
    cv2.circle(overlay, (int(r["cx"]), int(r["cy"])), 8, (0, 0, 255), -1)
    cv2.putText(overlay, f"t={r['t']:.1f}s",
                (int(r["cx"]) + 12, int(r["cy"])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
cv2.imwrite(os.path.join(OUT_DIR, "TRAJECTORY_OVERLAY.png"), overlay)
print("wrote TRAJECTORY_OVERLAY.png")

# Render close-up crops of the droplet at each sampled frame
crop = 200
for k, r in enumerate(samples):
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
    ret, frame = cap.read()
    if not ret:
        continue
    cx, cy = int(r["cx"]), int(r["cy"])
    H, W = frame.shape[:2]
    x0 = max(0, cx - crop)
    x1 = min(W, cx + crop)
    y0 = max(0, cy - crop)
    y1 = min(H, cy + crop)
    sub = frame[y0:y1, x0:x1].copy()
    # Draw a box and a small crosshair on the local centroid
    lcx, lcy = cx - x0, cy - y0
    cv2.rectangle(sub, (lcx - 25, lcy - 25), (lcx + 25, lcy + 25),
                  (0, 255, 0), 2)
    cv2.drawMarker(sub, (lcx, lcy), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(sub, f"f{r['frame']}  t={r['t']:.2f}s  area={int(r['area'])}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(OUT_DIR, f"closeup_{k}_f{r['frame']:05d}.png"), sub)
    print(f"  wrote closeup_{k}_f{r['frame']:05d}.png  centroid=({cx},{cy})")
cap.release()

# Also a matplotlib plot of the trajectory in pixel coords
xs = [r["cx"] for r in rows]
ys = [r["cy"] for r in rows]
ts = [r["t"] for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(xs, ys, '-', color='royalblue')
axes[0].scatter([r["cx"] for r in samples],
                [r["cy"] for r in samples],
                c='red', zorder=5)
axes[0].invert_yaxis()
axes[0].set_xlabel("x (pixels)")
axes[0].set_ylabel("y (pixels, top=0)")
axes[0].set_title("Tracked droplet path (pixel coords)")
axes[0].grid(True, alpha=0.4)

# displacement vs time (pixels)
x0, y0 = xs[0], ys[0]
disp_px = [np.hypot(x - x0, y - y0) for x, y in zip(xs, ys)]
axes[1].plot(ts, disp_px, '-', color='seagreen')
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Displacement (pixels)")
axes[1].set_title("Pixel displacement vs time")
axes[1].grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "TRAJECTORY_PLOT.png"), dpi=130)
plt.close()
print("wrote TRAJECTORY_PLOT.png")
