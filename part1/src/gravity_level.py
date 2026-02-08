import os
import csv
import numpy as np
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

# Input tilt-test log (organized location)
fname = os.path.join(DATA_DIR, "tilt_test.csv")

# If your accel is ±2g, 1g ~ 16384 counts (typical for many IMUs)
ACC_1G = 16384.0

# Gyro sensitivity depends on full-scale.
# Your codebase uses Gyro/32.8 => corresponds to 1000 dps full-scale.
GYRO_LSB_PER_DPS = 32.8  # counts per deg/s

# Complementary filter alpha (closer to 1 = trust gyro more short-term)
ALPHA = 0.98

# Output plot rate to satisfy lab requirement (10 samples/sec)
FS_OUT = 10.0


t, ax, ay, az, gx, gy, gz = [], [], [], [], [], [], []

with open(fname) as f:
    r = csv.DictReader(f)
    for row in r:
        t.append(float(row["t_sec"]))
        ax.append(float(row["ax"]))
        ay.append(float(row["ay"]))
        az.append(float(row["az"]))
        gx.append(float(row["gx"]))
        gy.append(float(row["gy"]))
        gz.append(float(row["gz"]))

t  = np.array(t, dtype=float)
ax = np.array(ax, dtype=float)
ay = np.array(ay, dtype=float)
az = np.array(az, dtype=float)
gx = np.array(gx, dtype=float)
gy = np.array(gy, dtype=float)
gz = np.array(gz, dtype=float)

if len(t) < 3:
    raise RuntimeError("Not enough samples in tilt_test.csv to compute pitch/roll.")

# --- Bias removal using first ~2 seconds as "flat + still" calibration ---
cal_mask = t < (t[0] + 2.0)
if not np.any(cal_mask):
    # fallback: use first 10 samples if time window is too short
    cal_mask = np.zeros_like(t, dtype=bool)
    cal_mask[:min(10, len(t))] = True

gx_bias = np.mean(gx[cal_mask])
gy_bias = np.mean(gy[cal_mask])
gz_bias = np.mean(gz[cal_mask])

ax_bias = np.mean(ax[cal_mask])
ay_bias = np.mean(ay[cal_mask])
az_bias = np.mean(az[cal_mask]) - ACC_1G  # force az to be ~1g at start

gx = gx - gx_bias
gy = gy - gy_bias
gz = gz - gz_bias

ax = ax - ax_bias
ay = ay - ay_bias
az = az - az_bias

# --- Accel-only angles (degrees) ---
# roll: left-right tilt, pitch: forward-back tilt
roll_acc  = np.degrees(np.arctan2(ay, az))
pitch_acc = np.degrees(np.arctan2(-ax, np.sqrt(ay**2 + az**2)))

# --- Gyro integration (degrees) ---
dt = np.diff(t, prepend=t[0])
gx_dps = gx / GYRO_LSB_PER_DPS
gy_dps = gy / GYRO_LSB_PER_DPS

roll_gyro  = np.cumsum(gx_dps * dt)   # x-rate integrates to roll
pitch_gyro = np.cumsum(gy_dps * dt)   # y-rate integrates to pitch

# --- Complementary filter fusion ---
roll_fused = np.zeros_like(t)
pitch_fused = np.zeros_like(t)

roll_fused[0] = roll_acc[0]
pitch_fused[0] = pitch_acc[0]

for i in range(1, len(t)):
    roll_pred  = roll_fused[i-1]  + gx_dps[i] * dt[i]
    pitch_pred = pitch_fused[i-1] + gy_dps[i] * dt[i]

    roll_fused[i]  = ALPHA * roll_pred  + (1 - ALPHA) * roll_acc[i]
    pitch_fused[i] = ALPHA * pitch_pred + (1 - ALPHA) * pitch_acc[i]

# -----------------------------
# Resample signals to 10 Hz for the output plot (lab requirement)
# -----------------------------
t0, t1 = t[0], t[-1]
if t1 <= t0:
    raise RuntimeError("Time vector is not increasing.")

t_uniform = np.arange(t0, t1, 1.0 / FS_OUT)

roll_acc_r   = np.interp(t_uniform, t, roll_acc)
roll_gyro_r  = np.interp(t_uniform, t, roll_gyro)
roll_fused_r = np.interp(t_uniform, t, roll_fused)

pitch_acc_r   = np.interp(t_uniform, t, pitch_acc)
pitch_gyro_r  = np.interp(t_uniform, t, pitch_gyro)
pitch_fused_r = np.interp(t_uniform, t, pitch_fused)

print(f"Input log effective rate ~{(len(t)-1)/(t[-1]-t[0]):.2f} Hz")
print(f"Output plot rate forced to {FS_OUT:.1f} Hz (resampled)")

# --- Plot (save into part1/plots) ---
plt.figure()
plt.plot(t_uniform, roll_acc_r, label="roll (accel)")
plt.plot(t_uniform, roll_gyro_r, label="roll (gyro integrated)")
plt.plot(t_uniform, roll_fused_r, label="roll (fused)")
plt.xlabel("time (s)")
plt.ylabel("angle (deg)")
plt.title("Gravity Level: Roll estimate (10 Hz output)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "part1_roll_plot.png"), dpi=200, bbox_inches="tight")

plt.figure()
plt.plot(t_uniform, pitch_acc_r, label="pitch (accel)")
plt.plot(t_uniform, pitch_gyro_r, label="pitch (gyro integrated)")
plt.plot(t_uniform, pitch_fused_r, label="pitch (fused)")
plt.xlabel("time (s)")
plt.ylabel("angle (deg)")
plt.title("Gravity Level: Pitch estimate (10 Hz output)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "part1_pitch_plot.png"), dpi=200, bbox_inches="tight")

print("Saved:",
      os.path.join(PLOTS_DIR, "part1_roll_plot.png"),
      "and",
      os.path.join(PLOTS_DIR, "part1_pitch_plot.png"))
