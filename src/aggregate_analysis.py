"""
Cross-video aggregation and physics analysis.

Reads every .../Batch_Outputs/<vol>uL/Attempt_*/tracking_data.csv produced
by batch_tracker.py and produces:

  Per volume:
    - displacement_<vol>uL.png   (all attempts overlaid)
    - velocity_<vol>uL.png       (all attempts overlaid, smoothed)

  Cross volume:
    - terminal_velocities.csv             (per attempt + mean +/- std)
    - terminal_velocity_vs_volume.png     (raw mean V_t with error bars)
    - normalised_velocity_vs_radius.png   (Ca = eta*V/gamma  vs  R/lc)
"""

import os
import glob
import csv
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------- Configuration ---------------------------------
WORKSPACE_DIR = "/Users/dhruv/Downloads/CLD880"
BATCH_DIR = os.path.join(WORKSPACE_DIR, "Batch_Outputs")
SUMMARY_DIR = os.path.join(BATCH_DIR, "Results")

# Fluid properties (water at room temp). Edit if you switch fluids.
RHO = 1000.0       # kg/m^3
G = 9.81           # m/s^2
GAMMA = 0.072      # N/m (surface tension)
ETA = 1.0e-3       # Pa.s (dynamic viscosity)


# ----------------------------- Helpers ---------------------------------------
def smooth(data, window=5):
    if len(data) < window:
        return np.asarray(data)
    return np.convolve(data, np.ones(window) / window, mode="valid")


def peak_sustained_velocity(velocities):
    """
    Terminal velocity = peak smoothed velocity reached during the slide.
    Avoids the end-of-track noise problem when the droplet leaves the frame.
    Always returns a strictly positive scalar.
    """
    v = np.asarray(velocities, dtype=float)
    if v.size < 5:
        return 0.0
    win = max(3, min(15, v.size // 10))
    sv = smooth(v, win)
    return float(abs(np.max(sv)))


# ----------------------------- Aggregation -----------------------------------
def collect():
    pat = re.compile(r"(\d+)uL[\\/]Attempt_(\d+)")
    files = glob.glob(os.path.join(
        BATCH_DIR, "*uL", "Attempt_*", "tracking_data.csv"))

    by_vol = {}
    for csv_file in files:
        m = pat.search(csv_file)
        if not m:
            continue
        vol = int(m.group(1))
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

        times = np.array(times)
        disps = np.array(disps)
        vels = np.array(vels)

        by_vol.setdefault(vol, []).append({
            "attempt": attempt,
            "time": times,
            "displacement": disps,
            "velocity": vels,
            "terminal_velocity": peak_sustained_velocity(vels),
        })
    return by_vol


# ----------------------------- Per-volume plots ------------------------------
def plot_per_volume(by_vol, summary_dir):
    for vol in sorted(by_vol):
        attempts = sorted(by_vol[vol], key=lambda a: a["attempt"])

        # Displacement
        plt.figure(figsize=(10, 6))
        for a in attempts:
            plt.plot(a["time"], a["displacement"],
                     linewidth=1.5, alpha=0.85,
                     label=f"Attempt {a['attempt']} "
                           f"(V_t = {a['terminal_velocity']:.2f} mm/s)")
        plt.title(f"Displacement vs. Time  ({vol} uL)")
        plt.xlabel("Time (s)")
        plt.ylabel("Displacement (mm)")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, f"displacement_{vol}uL.png"),
                    dpi=130)
        plt.close()

        # Velocity (smoothed)
        plt.figure(figsize=(10, 6))
        for a in attempts:
            v = a["velocity"]
            t = a["time"]
            win = max(3, min(15, len(v) // 10))
            if len(v) >= win:
                vs = smooth(v, win)
                ts = t[win - 1:]
            else:
                vs, ts = v, t
            plt.plot(ts, vs, linewidth=1.5, alpha=0.85,
                     label=f"Attempt {a['attempt']}")
        plt.title(f"Velocity vs. Time  ({vol} uL, smoothed)")
        plt.xlabel("Time (s)")
        plt.ylabel("Velocity (mm/s)")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, f"velocity_{vol}uL.png"),
                    dpi=130)
        plt.close()


# ----------------------------- Cross-volume plots ----------------------------
def write_terminal_velocity_csv(by_vol, summary_dir):
    out_path = os.path.join(summary_dir, "terminal_velocities.csv")
    means, stds, vols = [], [], sorted(by_vol)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Volume (uL)", "Attempt", "Terminal Velocity (mm/s)"])
        for vol in vols:
            tvs = []
            for a in sorted(by_vol[vol], key=lambda r: r["attempt"]):
                w.writerow([vol, a["attempt"], f"{a['terminal_velocity']:.4f}"])
                tvs.append(a["terminal_velocity"])
            mean = float(np.mean(tvs))
            std = float(np.std(tvs))
            means.append(mean)
            stds.append(std)
            w.writerow([f"Mean {vol}uL", "", f"{mean:.4f} +/- {std:.4f}"])
    return vols, np.array(means), np.array(stds)


def plot_terminal_velocity_vs_volume(volumes, means, stds, summary_dir):
    plt.figure(figsize=(10, 6))
    plt.errorbar(volumes, means, yerr=stds,
                 fmt="o-", color="darkblue", ecolor="red",
                 capsize=5, capthick=2, markersize=8, linewidth=1.5)
    plt.title("Terminal Velocity vs. Droplet Volume")
    plt.xlabel("Volume (uL)")
    plt.ylabel("Terminal Velocity (mm/s)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "terminal_velocity_vs_volume.png"),
                dpi=130)
    plt.close()


def plot_normalised(volumes, means, stds, summary_dir):
    """
    Capillary number Ca = eta * V / gamma
    Normalised radius R* = R / lc, with lc = sqrt(gamma / (rho * g))
    R is the equivalent spherical radius for the droplet volume.
    """
    lc = np.sqrt(GAMMA / (RHO * G))
    norm_radii = []
    Ca = []
    Ca_err = []

    for vol_uL, m, s in zip(volumes, means, stds):
        v_m3 = vol_uL * 1e-9                          # uL -> m^3
        R = (3.0 * v_m3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        norm_radii.append(R / lc)

        v_ms = m * 1e-3                               # mm/s -> m/s
        v_err = s * 1e-3
        Ca.append(ETA * v_ms / GAMMA)
        Ca_err.append(ETA * v_err / GAMMA)

    plt.figure(figsize=(10, 6))
    plt.errorbar(norm_radii, Ca, yerr=Ca_err,
                 fmt="o", color="darkblue", ecolor="red",
                 capsize=5, capthick=2, markersize=8)

    if len(norm_radii) >= 2:
        coeffs = np.polyfit(norm_radii, Ca, 1)
        p = np.poly1d(coeffs)
        x = np.linspace(min(norm_radii), max(norm_radii), 100)
        plt.plot(x, p(x), "--", color="green",
                 label=f"linear fit: Ca = {coeffs[0]:.2e} (R/lc) + {coeffs[1]:.2e}")
        plt.legend(loc="best")

    plt.title(r"Normalised Velocity (Ca) vs. Normalised Radius ($R/l_c$)")
    plt.xlabel(r"Normalised Radius  $R/l_c$")
    plt.ylabel(r"Capillary Number  $Ca = \eta V / \gamma$")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "normalised_velocity_vs_radius.png"),
                dpi=130)
    plt.close()


# ----------------------------- Main ------------------------------------------
def main():
    if not os.path.isdir(BATCH_DIR):
        print(f"No batch outputs at {BATCH_DIR}. Run batch_tracker.py first.")
        return
    os.makedirs(SUMMARY_DIR, exist_ok=True)

    by_vol = collect()
    if not by_vol:
        print(f"No tracking_data.csv files found under {BATCH_DIR}.")
        return

    print(f"Found data for volumes: {sorted(by_vol)}")
    plot_per_volume(by_vol, SUMMARY_DIR)
    volumes, means, stds = write_terminal_velocity_csv(by_vol, SUMMARY_DIR)
    plot_terminal_velocity_vs_volume(volumes, means, stds, SUMMARY_DIR)
    plot_normalised(volumes, means, stds, SUMMARY_DIR)

    print("\nSummary:")
    print(f"  {'vol(uL)':>8}  {'mean V_t (mm/s)':>18}  {'std (mm/s)':>12}  n")
    for v, m, s in zip(volumes, means, stds):
        n = len(by_vol[v])
        print(f"  {v:>8}  {m:>18.3f}  {s:>12.3f}  {n}")
    print(f"\nResults saved in: {SUMMARY_DIR}")


if __name__ == "__main__":
    main()
