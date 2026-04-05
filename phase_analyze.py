import numpy as np
import pandas as pd
import glob
import re
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# =============================
# SETTINGS
# =============================
CSV_PATTERN = "phase_calibration_*deg_*.csv"

# =============================
# HELPERS
# =============================
def extract_angle(filename):
    match = re.search(r'(-?\d+)deg', filename)
    return int(match.group(1))

def circular_stats(phases_rad):
    z = np.exp(1j * phases_rad)
    mean_angle = np.angle(np.mean(z))
    R = np.abs(np.mean(z))
    circ_var = 1 - R
    return mean_angle, circ_var, R

def count_kde_peaks(phases_rad):
    # KDE over circular domain
    x = np.linspace(-np.pi, np.pi, 500)
    kde = gaussian_kde(phases_rad)
    y = kde(x)

    # find peaks
    peaks = []
    for i in range(1, len(y)-1):
        if y[i] > y[i-1] and y[i] > y[i+1]:
            peaks.append(x[i])

    return len(peaks), x, y

# =============================
# MAIN LOOP
# =============================
files = sorted(glob.glob(CSV_PATTERN))

all_results = []

for file in files:
    print(f"\nProcessing {file}")

    df = pd.read_csv(file)

    # =============================
    # DATA
    # =============================
    time = df["time_sec"].values
    phase_deg = df["phase_deg"].values
    snr0 = df["snr0"].values
    snr1 = df["snr1"].values

    # convert to radians (WRAP BACK!)
    phase_rad = np.deg2rad(phase_deg)
    phase_rad = np.angle(np.exp(1j * phase_rad))  # ensure wrapping

    # =============================
    # CIRCULAR STATS
    # =============================
    mean_angle, circ_var, R = circular_stats(phase_rad)

    # =============================
    # KDE PEAKS (MULTIPATH)
    # =============================
    n_peaks, x_kde, y_kde = count_kde_peaks(phase_rad)

    # =============================
    # PRINT RESULTS
    # =============================
    print(f"Angle: {extract_angle(file)} deg")
    print(f"Circular Mean (deg): {np.rad2deg(mean_angle):.2f}")
    print(f"Circular Variance: {circ_var:.4f}")
    print(f"Resultant Length R: {R:.4f}")
    print(f"KDE Peaks (multipath): {n_peaks}")

    all_results.append([
        extract_angle(file),
        np.rad2deg(mean_angle),
        circ_var,
        R,
        n_peaks
    ])

    # =============================
    # ===== PLOTS =====
    # =============================

    # # -----------------------------
    # # 1. POLAR HISTOGRAM
    # # -----------------------------
    # plt.figure()
    # ax = plt.subplot(111, projection='polar')
    # ax.hist(phase_rad, bins=60)
    # ax.set_title(f"Polar Histogram ({file})")

    # # -----------------------------
    # # 2. LINEAR HISTOGRAM
    # # -----------------------------
    # plt.figure()
    # plt.hist(np.rad2deg(phase_rad), bins=60)
    # plt.title(f"Linear Phase Histogram ({file})")
    # plt.xlabel("Phase (deg)")
    # plt.ylabel("Count")

    # # -----------------------------
    # # 3. PHASE vs TIME
    # # -----------------------------
    # plt.figure()
    # plt.plot(time, np.rad2deg(phase_rad), '.', markersize=2)
    # plt.title(f"Phase vs Time ({file})")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Phase (deg)")

    # # -----------------------------
    # # 4. SNR vs PHASE
    # # -----------------------------
    # plt.figure()
    # plt.scatter(np.rad2deg(phase_rad), snr0, s=2, label="SNR0")
    # plt.scatter(np.rad2deg(phase_rad), snr1, s=2, label="SNR1")
    # plt.title(f"SNR vs Phase ({file})")
    # plt.xlabel("Phase (deg)")
    # plt.ylabel("SNR")
    # plt.legend()

    # # -----------------------------
    # # KDE PLOT
    # # -----------------------------
    # plt.figure()
    # plt.plot(np.rad2deg(x_kde), y_kde)
    # plt.title(f"KDE Phase Distribution ({file})")
    # plt.xlabel("Phase (deg)")
    # plt.ylabel("Density")

# =============================
# SUMMARY TABLE
# =============================
summary_df = pd.DataFrame(all_results, columns=[
    "Angle",
    "Circular Mean (deg)",
    "Circular Variance",
    "R",
    "KDE Peaks"
])

print("\n===== SUMMARY =====")
print(summary_df.sort_values("Angle"))

plt.show()