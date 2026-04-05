import pandas as pd
import numpy as np
import glob
import re
import matplotlib.pyplot as plt
import os
from scipy.stats import gaussian_kde

# =============================
# SETTINGS
# =============================
CSV_PATTERN = "phase_calibration_*deg_6min.csv"
OUTPUT_FOLDER = "doa_analysis_plots"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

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
    x = np.linspace(-np.pi, np.pi, 500)
    kde = gaussian_kde(phases_rad)
    y = kde(x)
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
    
    time = df["time_sec"].values
    phase_deg = df["phase_deg"].values
    snr0 = df["snr0"].values
    snr1 = df["snr1"].values
    phase_rad = np.deg2rad(phase_deg)
    phase_rad = np.angle(np.exp(1j * phase_rad))  # wrap
    
    mean_angle, circ_var, R = circular_stats(phase_rad)
    n_peaks, x_kde, y_kde = count_kde_peaks(phase_rad)
    
    gt = extract_angle(file)
    print(f"Angle: {gt}° | R: {R:.4f} | Var: {circ_var:.4f} | KDE Peaks: {n_peaks}")
    
    all_results.append([gt, np.rad2deg(mean_angle), circ_var, R, n_peaks])
    
    # ==================== SAVE ALL 5 PLOTS ====================
    base = f"GT_{gt}deg"
    
    # 1. Polar Histogram
    plt.figure(figsize=(5,5))
    ax = plt.subplot(111, projection='polar')
    ax.hist(phase_rad, bins=60, alpha=0.7)
    ax.set_title(f"Polar Histogram - {base}")
    plt.savefig(f"{OUTPUT_FOLDER}/{base}_polar_hist.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 2. Linear Histogram
    plt.figure(figsize=(6,4))
    plt.hist(np.rad2deg(phase_rad), bins=60, alpha=0.7)
    plt.title(f"Linear Phase Histogram - {base}")
    plt.xlabel("Phase (deg)")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{OUTPUT_FOLDER}/{base}_linear_hist.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 3. Phase vs Time
    plt.figure(figsize=(8,4))
    plt.plot(time, np.rad2deg(phase_rad), '.', markersize=2)
    plt.title(f"Phase vs Time - {base}")
    plt.xlabel("Time (s)")
    plt.ylabel("Phase (deg)")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{OUTPUT_FOLDER}/{base}_phase_vs_time.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 4. SNR vs Phase
    plt.figure(figsize=(6,4))
    plt.scatter(np.rad2deg(phase_rad), snr0, s=2, label="SNR0", alpha=0.6)
    plt.scatter(np.rad2deg(phase_rad), snr1, s=2, label="SNR1", alpha=0.6)
    plt.title(f"SNR vs Phase - {base}")
    plt.xlabel("Phase (deg)")
    plt.ylabel("SNR")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{OUTPUT_FOLDER}/{base}_snr_vs_phase.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 5. KDE
    plt.figure(figsize=(6,4))
    plt.plot(np.rad2deg(x_kde), y_kde)
    plt.title(f"KDE Phase Distribution - {base} (R={R:.3f}, {n_peaks} peaks)")
    plt.xlabel("Phase (deg)")
    plt.ylabel("Density")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{OUTPUT_FOLDER}/{base}_kde.png", bbox_inches='tight', dpi=300)
    plt.close()

# =============================
# GLOBAL R vs ANGLE PLOT (Fig 6 for your paper)
# =============================
summary_df = pd.DataFrame(all_results, columns=["Angle", "Circular Mean (deg)", "Circular Variance", "R", "KDE Peaks"])
summary_df = summary_df.sort_values("Angle")
summary_df.to_csv('circular_stats_summary.csv', index=False)
print("\n===== FULL SUMMARY TABLE =====")
print(summary_df)

angles = summary_df["Angle"].values
R_values = summary_df["R"].values

plt.figure(figsize=(7, 4))
plt.bar(angles, R_values, color='steelblue', edgecolor='black', width=8)
plt.axhline(0.95, color='green', linestyle='--', label='Clean single-path (R ≥ 0.95)')
plt.axhline(0.75, color='red', linestyle='--', label='Multipath failure (R < 0.75)')
plt.xlabel('Ground Truth Angle (°)')
plt.ylabel('Resultant Length R')
plt.title('Multipath Degradation: R vs GT Angle (All 13 Datasets)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('Fig6_R_vs_Angle.png', bbox_inches='tight', dpi=300)
plt.close()

print(f"\n✅ ALL DONE.")
print(f"   • 65 PNG plots saved in folder: {OUTPUT_FOLDER}/")
print(f"   • Fig6_R_vs_Angle.png (ready for LaTeX)")
print(f"   • circular_stats_summary.csv")
print(f"   • Summary table printed above")