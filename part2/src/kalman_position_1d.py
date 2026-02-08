import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
PART2_DIR = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(PART2_DIR, "data")
PLOTS_DIR = os.path.join(PART2_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

fname = os.path.join(DATA_DIR, "pos_6ft_out_back2.csv")

ACC_1G = 16384.0
GYRO_LSB_PER_DPS = 32.8
G = 9.80665

def load_csv(path):
    t, ax, ay, az, gx, gy, gz = [], [], [], [], [], [], []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            t.append(float(row["t_sec"]))
            ax.append(float(row["ax"]))
            ay.append(float(row["ay"]))
            az.append(float(row["az"]))
            gx.append(float(row["gx"]))
            gy.append(float(row["gy"]))
            gz.append(float(row["gz"]))
    return map(np.array, (t, ax, ay, az, gx, gy, gz))

def accel_to_mps2(a):
    return (a / ACC_1G) * G

def gyro_to_dps(g):
    return g / GYRO_LSB_PER_DPS

def main():
    t, ax_c, ay_c, az_c, gx_c, gy_c, gz_c = load_csv(fname)

    dt = np.diff(t, prepend=t[0])
    dt[0] = np.median(dt[1:])

    ax = accel_to_mps2(ax_c)
    ay = accel_to_mps2(ay_c)
    az = accel_to_mps2(az_c)

    gx = gyro_to_dps(gx_c)
    gy = gyro_to_dps(gy_c)
    gz = gyro_to_dps(gz_c)

    # ---- gravity + bias removal ----
    pitch = np.arctan2(-ax, np.sqrt(ay*ay + az*az))
    g_x = -G * np.sin(pitch)
    a_lin_x = ax - g_x

    cal_mask = t < (t[0] + 3.0)
    a_lin_x -= np.mean(a_lin_x[cal_mask])

    # ---- still detector (same as step 5b) ----
    gyro_mag = np.sqrt(gx*gx + gy*gy + gz*gz)
    W = 4

    def moving_std(x, W):
        out = np.zeros_like(x)
        for i in range(len(x)):
            j0 = max(0, i - W + 1)
            out[i] = np.std(x[j0:i+1])
        return out

    gyro_std = moving_std(gyro_mag, W)
    alin_std = moving_std(a_lin_x, W)

    still = (gyro_mag < 8.0) & (gyro_std < 5.0) & (alin_std < 0.01)

    # ---- Kalman filter ----
    x = np.array([0.0, 0.0])     # [pos, vel]
    P = np.diag([1e-3, 1e-2])

    sigma_a = 0.8        # accel noise (m/s^2)
    R_zupt = 0.02**2     # velocity measurement noise

    pos = np.zeros_like(t)
    vel = np.zeros_like(t)

    for k in range(1, len(t)):
        dtk = dt[k]

        F = np.array([[1.0, dtk],
                      [0.0, 1.0]])
        B = np.array([0.5 * dtk**2,
                      dtk])

        Q = sigma_a**2 * np.array([[0.25*dtk**4, 0.5*dtk**3],
                                   [0.5*dtk**3,  dtk**2]])

        # predict
        x = F @ x + B * a_lin_x[k]
        P = F @ P @ F.T + Q

        # ZUPT update (velocity = 0)
        if still[k]:
            H = np.array([[0.0, 1.0]])
            z = np.array([0.0])
            y = z - H @ x
            S = H @ P @ H.T + R_zupt
            K = P @ H.T / S
            x = x + (K.flatten() * y)
            P = (np.eye(2) - K @ H) @ P

        pos[k] = x[0]
        vel[k] = x[1]

    # ---- plots ----
    plt.figure()
    plt.plot(t, pos, label="Kalman position x (m)")

    # ---- FIX Y AXIS ----
    ylim = max(abs(pos)) * 1.2   # symmetric margin
    plt.ylim(-ylim, ylim)

    plt.xlabel("time (s)")
    plt.ylabel("position (m)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "part2_kalman_position.png"), dpi=200)


    final_ft = pos[-1] * 3.28084
    print(f"Final Kalman position: {final_ft:.3f} ft")

if __name__ == "__main__":
    main()
