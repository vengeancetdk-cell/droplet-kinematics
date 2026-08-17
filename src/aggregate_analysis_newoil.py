"""
Cross-video aggregation for the New_oil dataset (light paraffin, 5.0-5.9 uL).

Adapted from aggregate_analysis.py to:
  * read Batch_Outputs_NewOil/<vol>uL/Attempt_*/tracking_data.csv,
  * accept decimal volume folder names (5uL, 5.1uL, 5.9uL, ...),
  * write all results to Batch_Outputs_NewOil/Results/.

Run after batch_tracker_newoil.py.
"""

import os
import glob
import csv
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aggregate_analysis as agg


# ----------------------------- Configuration ---------------------------------
WORKSPACE_DIR = "/Users/dhruv/Downloads/CLD880"
BATCH_DIR = os.path.join(WORKSPACE_DIR, "Batch_Outputs_NewOil")
SUMMARY_DIR = os.path.join(BATCH_DIR, "Results")

# How much of each trajectory to chip off as exit transients.
# Small fast drops on a slick paraffin film cross the slide in 20-60 frames;
# the last fraction is the droplet leaving the FOV (bbox grabs an edge,
# centroid jitters, V_inst goes nonsense). Trimming a UNIFORM fraction
# from every run is defensible and keeps the rule pre-declared.
#
# - HEAD_TRIM_FRAC: ignore the first fraction (release transient, drop
#   accelerating from rest). Set to 0 if the manual SPACE-pause already
#   anchors at terminal-ish speed.
# - TAIL_TRIM_FRAC: ignore the last fraction (exit transient).
# Override with env vars NEWOIL_HEAD_TRIM / NEWOIL_TAIL_TRIM if you want
# to sweep without editing the file.
HEAD_TRIM_FRAC = float(os.environ.get("NEWOIL_HEAD_TRIM", "0.10"))
TAIL_TRIM_FRAC = float(os.environ.get("NEWOIL_TAIL_TRIM", "0.15"))

# Override the shared core's paths so anything that reads agg.BATCH_DIR /
# agg.SUMMARY_DIR uses the New_oil locations.
agg.BATCH_DIR = BATCH_DIR
agg.SUMMARY_DIR = SUMMARY_DIR


def trim_trajectory(times, disps, vels,
                    head_frac=HEAD_TRIM_FRAC, tail_frac=TAIL_TRIM_FRAC):
    """
    Slice off the leading `head_frac` and trailing `tail_frac` of a run.
    Returns the trimmed (times, displacement, velocity) arrays unchanged
    if the run is too short to support the trim (we keep at least 5 pts).
    """
    n = len(times)
    if n < 8:
        return times, disps, vels
    head = int(round(head_frac * n))
    tail = int(round(tail_frac * n))
    lo = max(0, head)
    hi = max(lo + 5, n - tail)
    return times[lo:hi], disps[lo:hi], vels[lo:hi]


# ----------------------------- Aggregation -----------------------------------
VOL_PAT = re.compile(r"(\d+(?:\.\d+)?)uL[\\/]Attempt_(\d+)")


def _vol_key(vol_float):
    """Stable display label for a numeric volume."""
    if abs(vol_float - round(vol_float)) < 1e-9:
        return f"{int(round(vol_float))}"
    return f"{vol_float:g}"


def collect():
    files = glob.glob(os.path.join(
        BATCH_DIR, "*uL", "Attempt_*", "tracking_data.csv"))

    by_vol = {}
    for csv_file in files:
        m = VOL_PAT.search(csv_file)
        if not m:
            continue
        vol = float(m.group(1))
        attempt = int(m.group(2))

        times, disps, vels = [], [], []
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    times.append(float(row["Time (s)"]))
                    disps.append(float(row["Displacement"]))
                    vels.append(float(row["Velocity"]))
                except (ValueError, KeyError):
                    continue
        if len(times) < 5:
            continue

        times = np.asarray(times)
        disps = np.asarray(disps)
        vels = np.asarray(vels)
        n_raw = len(times)
        times, disps, vels = trim_trajectory(times, disps, vels)

        by_vol.setdefault(vol, []).append({
            "attempt": attempt,
            "time": times,
            "displacement": disps,
            "velocity": vels,
            "terminal_velocity": agg.peak_sustained_velocity(vels),
            "n_raw": n_raw,
            "n_kept": len(times),
        })
    return by_vol


# ----------------------------- Per-volume plots ------------------------------
def plot_per_volume(by_vol, summary_dir):
    for vol in sorted(by_vol):
        attempts = sorted(by_vol[vol], key=lambda a: a["attempt"])
        label = _vol_key(vol)

        plt.figure(figsize=(10, 6))
        for a in attempts:
            plt.plot(a["time"], a["displacement"],
                     linewidth=1.5, alpha=0.85,
                     label=f"Attempt {a['attempt']} "
                           f"(V_t = {a['terminal_velocity']:.2f} mm/s)")
        plt.title(f"Displacement vs. Time  ({label} uL)")
        plt.xlabel("Time (s)")
        plt.ylabel("Displacement (mm)")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, f"displacement_{label}uL.png"),
                    dpi=130)
        plt.close()

        plt.figure(figsize=(10, 6))
        for a in attempts:
            v = a["velocity"]
            t = a["time"]
            win = max(3, min(15, len(v) // 10))
            if len(v) >= win:
                vs = agg.smooth(v, win)
                ts = t[win - 1:]
            else:
                vs, ts = v, t
            plt.plot(ts, vs, linewidth=1.5, alpha=0.85,
                     label=f"Attempt {a['attempt']}")
        plt.title(f"Velocity vs. Time  ({label} uL, smoothed)")
        plt.xlabel("Time (s)")
        plt.ylabel("Velocity (mm/s)")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, f"velocity_{label}uL.png"),
                    dpi=130)
        plt.close()


def write_terminal_velocity_csv(by_vol, summary_dir):
    out_path = os.path.join(summary_dir, "terminal_velocities.csv")
    means, stds, vols = [], [], sorted(by_vol)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Volume (uL)", "Attempt", "Terminal Velocity (mm/s)"])
        for vol in vols:
            tvs = []
            for a in sorted(by_vol[vol], key=lambda r: r["attempt"]):
                w.writerow([_vol_key(vol), a["attempt"],
                            f"{a['terminal_velocity']:.4f}"])
                tvs.append(a["terminal_velocity"])
            mean = float(np.mean(tvs))
            std = float(np.std(tvs))
            means.append(mean)
            stds.append(std)
            w.writerow([f"Mean {_vol_key(vol)}uL", "",
                        f"{mean:.4f} +/- {std:.4f}"])
    return np.array(vols, dtype=float), np.array(means), np.array(stds)


# ----------------------------- Main ------------------------------------------
def main():
    if not os.path.isdir(BATCH_DIR):
        print(f"No batch outputs at {BATCH_DIR}. "
              "Run batch_tracker_newoil.py first.")
        return
    os.makedirs(SUMMARY_DIR, exist_ok=True)

    by_vol = collect()
    if not by_vol:
        print(f"No tracking_data.csv files found under {BATCH_DIR}.")
        return

    print(f"Found data for volumes: "
          f"{[_vol_key(v) for v in sorted(by_vol)]}")
    print(f"Trim policy: head={HEAD_TRIM_FRAC*100:.0f}% "
          f"tail={TAIL_TRIM_FRAC*100:.0f}% of each run.")
    plot_per_volume(by_vol, SUMMARY_DIR)
    volumes, means, stds = write_terminal_velocity_csv(by_vol, SUMMARY_DIR)
    agg.plot_terminal_velocity_vs_volume(volumes, means, stds, SUMMARY_DIR)
    agg.plot_normalised(volumes, means, stds, SUMMARY_DIR)

    print("\nSummary:")
    print(f"  {'vol(uL)':>8}  {'mean V_t (mm/s)':>18}  "
          f"{'std (mm/s)':>12}  n   frames(raw->kept)")
    for v, m, s in zip(volumes, means, stds):
        runs = by_vol[v]
        frame_str = "  ".join(f"{a['n_raw']}->{a['n_kept']}" for a in runs)
        print(f"  {_vol_key(v):>8}  {m:>18.3f}  {s:>12.3f}  "
              f"{len(runs):<3} {frame_str}")
    print(f"\nResults saved in: {SUMMARY_DIR}")


if __name__ == "__main__":
    main()
