import numpy as np
import pandas as pd
import glob
import re

# =============================
# SETTINGS
# =============================
CSV_PATTERN = "phase_calibration_*deg_*.csv"
WINDOW_SIZE = 20
STRIDE = 10
SNR_THRESHOLD = 0.2   # filter bad samples

# =============================
# HELPER: Extract angle
# =============================
def extract_angle(filename):
    match = re.search(r'(-?\d+)deg', filename)
    return float(match.group(1))

# =============================
# HELPER: Circular smoothing
# =============================
def circular_mean(phases_rad):
    return np.angle(np.mean(np.exp(1j * phases_rad)))

# =============================
# MAIN
# =============================
X_data = []
y_data = []

files = sorted(glob.glob(CSV_PATTERN))

print("Processing files...\n")

for file in files:
    angle = extract_angle(file)
    
    # ❌ Skip bad angles (based on your analysis)
    if angle in [70, -30]:
        print(f"Skipping {angle}° (unstable)")
        continue

    print(f"Processing {angle}°")

    df = pd.read_csv(file)

    phase_deg = df["phase_deg"].values
    snr0 = df["snr0"].values
    snr1 = df["snr1"].values

    # =============================
    # STEP 1: Convert to radians
    # =============================
    phase_rad = np.deg2rad(phase_deg)

    # =============================
    # STEP 2: Convert to complex form
    # =============================
    x = np.cos(phase_rad)
    y = np.sin(phase_rad)

    # =============================
    # STEP 3: SNR filtering
    # =============================
    snr = (snr0 + snr1) / 2
    mask = snr > SNR_THRESHOLD

    x = x[mask]
    y = y[mask]
    snr = snr[mask]

    # =============================
    # STEP 4: Sliding window
    # =============================
    N = len(x)

    for i in range(0, N - WINDOW_SIZE, STRIDE):
        x_win = x[i:i+WINDOW_SIZE]
        y_win = y[i:i+WINDOW_SIZE]
        snr_win = snr[i:i+WINDOW_SIZE]

        # =============================
        # STEP 5: Circular averaging
        # =============================
        z = x_win + 1j * y_win
        z_mean = np.mean(z)

        x_mean = np.real(z_mean)
        y_mean = np.imag(z_mean)

        # normalize (important!)
        norm = np.sqrt(x_mean**2 + y_mean**2)
        if norm == 0:
            continue

        x_mean /= norm
        y_mean /= norm

        # =============================
        # STEP 6: Additional features
        # =============================
        snr_mean = np.mean(snr_win)

        # circular variance
        R = np.abs(z_mean)
        circ_var = 1 - R

        # =============================
        # FINAL FEATURE VECTOR
        # =============================
        features = [
            x_mean,
            y_mean,
            snr_mean,
            circ_var
        ]

        X_data.append(features)
        y_data.append(angle)

# =============================
# SAVE DATA
# =============================
X_data = np.array(X_data)
y_data = np.array(y_data)

np.save("X_data.npy", X_data)
np.save("y_data.npy", y_data)

print("\nDone!")
print("X shape:", X_data.shape)
print("y shape:", y_data.shape)