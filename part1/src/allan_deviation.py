import os
import numpy as np
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------
# Robust paths (run from anywhere)
# -----------------------------
HERE = os.path.dirname(__file__)
PART1_DIR = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(PART1_DIR, "data")
PLOTS_DIR = os.path.join(PART1_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

fname = os.path.join(DATA_DIR, "stationary_imu_20min.csv")


def allan_deviation(x, fs):
    """
    Simple (non-overlapping) Allan deviation implementation.
    Returns taus (s), adev.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 4:
        return np.array([]), np.array([])

    max_m = int(np.log2(N // 2))
    taus, adevs = [], []

    for k in range(1, max_m):
        m = 2 ** k
        tau = m / fs

        # cluster averages (non-overlapping)
        y = np.array([np.mean(x[i:i + m]) for i in range(0, N - m + 1, m)])
        if len(y) < 2:
            break

        diff = np.diff(y)
        adev = np.sqrt(0.5 * np.mean(diff ** 2))

        taus.append(tau)
        adevs.append(adev)

    return np.array(taus), np.array(adevs)


def _estimate_breakpoints(taus, adev):
    """
    Estimate key Allan deviation breakpoints using log-log slope:
      - ARW region ~ slope -1/2 (small tau)
      - Bias instability ~ minimum
      - RRW region ~ slope +1/2 (large tau)

    Returns dict with tau_arw, tau_bias, tau_rrw and their indices.
    """
    taus = np.asarray(taus, dtype=float)
    adev = np.asarray(adev, dtype=float)

    # guard
    m = (taus > 0) & (adev > 0)
    taus = taus[m]
    adev = adev[m]
    if len(taus) < 6:
        return None

    logt = np.log10(taus)
    loga = np.log10(adev)

    # slope d(log adev)/d(log tau)
    slope = np.gradient(loga, logt)

    # Bias instability ~ minimum Allan deviation
    i_bias = int(np.argmin(adev))

    # ARW: search early part (first ~40%) for slope closest to -0.5
    n = len(taus)
    i_arw = int(np.argmin(np.abs(slope[: max(2, int(0.4 * n))] - (-0.5))))

    # RRW: search late part (last ~40%) for slope closest to +0.5
    start = int(0.6 * n)
    i_rrw_local = int(np.argmin(np.abs(slope[start:] - (+0.5))))
    i_rrw = start + i_rrw_local

    return {
        "tau_arw": float(taus[i_arw]), "i_arw": i_arw,
        "tau_bias": float(taus[i_bias]), "i_bias": i_bias,
        "tau_rrw": float(taus[i_rrw]), "i_rrw": i_rrw,
    }


# --- Load CSV ---
gx, gy, gz = [], [], []
ax, ay, az = [], [], []
t = []

with open(fname, "r") as f:
    r = csv.DictReader(f)
    for row in r:
        if "t_sec" in row and row["t_sec"]:
            t.append(float(row["t_sec"]))

        gx.append(float(row["gx"]))
        gy.append(float(row["gy"]))
        gz.append(float(row["gz"]))
        ax.append(float(row["ax"]))
        ay.append(float(row["ay"]))
        az.append(float(row["az"]))

# --- Determine sampling rate from timestamps (fallback to 10 Hz) ---
fs = 10.0
if len(t) >= 2:
    t = np.array(t, dtype=float)
    dt = np.median(np.diff(t))
    if dt > 0:
        fs = 1.0 / dt

print(f"Using sampling rate fs = {fs:.3f} Hz")
print(f"Loaded {len(gx)} samples from {fname}")

# --- Compute Allan deviation ---
tau_gx, adev_gx = allan_deviation(gx, fs)
tau_gy, adev_gy = allan_deviation(gy, fs)
tau_gz, adev_gz = allan_deviation(gz, fs)

tau_ax, adev_ax = allan_deviation(ax, fs)
tau_ay, adev_ay = allan_deviation(ay, fs)
tau_az, adev_az = allan_deviation(az, fs)

# Use gyro combined curve to estimate breakpoints (cleaner than per-axis)
# (RMS across axes at each tau)
if len(tau_gx) and len(tau_gy) and len(tau_gz):
    taus_common = tau_gx  # same taus for all axes
    adev_g_rms = np.sqrt((adev_gx**2 + adev_gy**2 + adev_gz**2) / 3.0)
else:
    taus_common = tau_gx
    adev_g_rms = adev_gx

bp = _estimate_breakpoints(taus_common, adev_g_rms)

# --- Plot gyro ---
plt.figure()
if len(tau_gx): plt.loglog(tau_gx, adev_gx, label="gx")
if len(tau_gy): plt.loglog(tau_gy, adev_gy, label="gy")
if len(tau_gz): plt.loglog(tau_gz, adev_gz, label="gz")

# Add breakpoint markers (gyro)
if bp is not None:
    plt.axvline(bp["tau_arw"], linestyle="--")
    plt.axvline(bp["tau_bias"], linestyle="--")
    plt.axvline(bp["tau_rrw"], linestyle="--")

    y_top = max(np.max(adev_gx) if len(adev_gx) else 1,
                np.max(adev_gy) if len(adev_gy) else 1,
                np.max(adev_gz) if len(adev_gz) else 1)

    # place text at ~70% of top to avoid clipping
    y_txt = y_top * 0.7
    plt.text(bp["tau_arw"], y_txt, "ARW (slope≈-1/2)", rotation=90, va="top", ha="right")
    plt.text(bp["tau_bias"], y_txt, "Bias Instability (min)", rotation=90, va="top", ha="right")
    plt.text(bp["tau_rrw"], y_txt, "RRW (slope≈+1/2)", rotation=90, va="top", ha="right")

plt.xlabel("Averaging time τ (s)")
plt.ylabel("Allan deviation (units of gyro signal)")
plt.title("Gyroscope Allan Deviation (breakpoints marked)")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
gyro_out = os.path.join(PLOTS_DIR, "allan_gyro.png")
plt.savefig(gyro_out, dpi=200, bbox_inches="tight")

# --- Plot accel ---
plt.figure()
if len(tau_ax): plt.loglog(tau_ax, adev_ax, label="ax")
if len(tau_ay): plt.loglog(tau_ay, adev_ay, label="ay")
if len(tau_az): plt.loglog(tau_az, adev_az, label="az")
plt.xlabel("Averaging time τ (s)")
plt.ylabel("Allan deviation (units of accel signal)")
plt.title("Accelerometer Allan Deviation")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
accel_out = os.path.join(PLOTS_DIR, "allan_accel.png")
plt.savefig(accel_out, dpi=200, bbox_inches="tight")

print(f"Saved {gyro_out} and {accel_out}")

if bp is not None:
    print("Estimated gyro breakpoints:")
    print(f"  ARW   tau ≈ {bp['tau_arw']:.3g} s")
    print(f"  Bias  tau ≈ {bp['tau_bias']:.3g} s")
    print(f"  RRW   tau ≈ {bp['tau_rrw']:.3g} s")
else:
    print("Not enough points to estimate breakpoints reliably.")
