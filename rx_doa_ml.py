import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import numpy as np
import uhd
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import csv

# =============================
# PARAMETERS
# =============================
FS = 1e6
FC = 833e6
RX_GAIN = 60
NSAMPS = 4096
TONE_FREQ = 100e3
SERIAL = "serial=31171D2"

N_AVG = 300
N_RUNS = 5
WINDOW = 20

LOG_TIME = 15
LOG_FILE = "doa_log.csv"

# =============================
# MODEL
# =============================
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.net(x)

model = SimpleModel()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# =============================
# USRP SETUP
# =============================
usrp = uhd.usrp.MultiUSRP(SERIAL)

usrp.set_clock_source("external")
usrp.set_time_source("external")
usrp.set_time_unknown_pps(uhd.types.TimeSpec(0.0))
time.sleep(1.0)

print("Ref lock:", usrp.get_mboard_sensor("ref_locked"))

usrp.set_rx_rate(FS)
usrp.set_rx_freq(FC, 0)
usrp.set_rx_freq(FC, 1)
usrp.set_rx_gain(RX_GAIN, 0)
usrp.set_rx_gain(RX_GAIN, 1)
usrp.set_rx_antenna("RX2", 0)
usrp.set_rx_antenna("RX2", 1)

# =============================
# CALIBRATION FUNCTION
# =============================
def single_calibration():
    rx_args = uhd.usrp.StreamArgs("fc32", "sc16")
    rx_args.channels = [0, 1]
    rx_streamer = usrp.get_rx_stream(rx_args)

    rx_buffer = np.zeros((2, NSAMPS), dtype=np.complex64)
    metadata = uhd.types.RXMetadata()

    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = False
    cmd.time_spec = usrp.get_time_now() + uhd.types.TimeSpec(0.2)
    rx_streamer.issue_stream_cmd(cmd)

    time.sleep(0.3)

    for _ in range(5):
        rx_streamer.recv(rx_buffer, metadata)

    freq_bin = int(TONE_FREQ * NSAMPS / FS)
    acc = 0+0j

    for _ in range(N_AVG):
        rx_streamer.recv(rx_buffer, metadata)
        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            continue

        X0 = np.fft.fft(rx_buffer[0])
        X1 = np.fft.fft(rx_buffer[1])

        tone0 = X0[freq_bin]
        tone1 = X1[freq_bin]

        if np.abs(tone0) > 1e-6 and np.abs(tone1) > 1e-6:
            acc += tone1 * np.conj(tone0)

    return np.angle(acc)

# =============================
# CALIBRATION
# =============================
print("\n=== CALIBRATION (Point to 0°) ===")

phases = []
for i in range(N_RUNS):
    phase = single_calibration()
    phases.append(phase)
    print(f"Run {i+1}: {np.rad2deg(phase):.2f}°")

phases = np.array(phases)

median = np.median(phases)
mask = np.abs(phases - median) < np.deg2rad(5)
phases = phases[mask]

z = np.exp(1j * phases)
PHASE_OFFSET = np.angle(np.mean(z))

print(f"\nFinal offset: {np.rad2deg(PHASE_OFFSET):.2f}°")

# =============================
# STREAM SETUP
# =============================
rx_args = uhd.usrp.StreamArgs("fc32", "sc16")
rx_args.channels = [0, 1]
rx_streamer = usrp.get_rx_stream(rx_args)

rx_buffer = np.zeros((2, NSAMPS), dtype=np.complex64)
metadata = uhd.types.RXMetadata()

cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
cmd.stream_now = False
cmd.time_spec = usrp.get_time_now() + uhd.types.TimeSpec(0.2)
rx_streamer.issue_stream_cmd(cmd)

time.sleep(0.3)

for _ in range(5):
    rx_streamer.recv(rx_buffer, metadata)

freq_bin = int(TONE_FREQ * NSAMPS / FS)

c = 3e8
lam = c / FC
d = lam / 2

# =============================
# SESSION LOOP
# =============================
while True:

    session_id = int(time.time())

    ground_truth = float(input("\nEnter ground truth angle (deg): "))
    print(f"Ground truth = {ground_truth}°")

    f = open(LOG_FILE, "a", newline="")
    writer = csv.writer(f)

    # Write header if file is empty
    if f.tell() == 0:
        writer.writerow([
            "session_id",
            "ground_truth",
            "time",
            "phase_raw_deg",
            "phase_cal_deg",
            "tone0_real", "tone0_imag",
            "tone1_real", "tone1_imag",
            "snr",
            "circ_var",
            "doa_classical",
            "doa_ml",
            "err_classical",
            "err_ml"
        ])

    log_start = time.time()
    z_buffer = []

    print("\n=== LOGGING STARTED ===")

    plt.ion()
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111, polar=True)

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)

    line, = ax.plot([0, 0], [0, 1], linewidth=3)

    while True:

        rx_streamer.recv(rx_buffer, metadata)
        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            continue

        X0 = np.fft.fft(rx_buffer[0])
        X1 = np.fft.fft(rx_buffer[1])

        tone0 = X0[freq_bin]
        tone1 = X1[freq_bin]

        phase = np.angle(tone1 * np.conj(tone0))
        phase_cal = phase - PHASE_OFFSET

        phase_raw_deg = np.rad2deg(phase)
        phase_cal_deg = np.rad2deg(phase_cal)

        sin_theta = phase_cal * lam / (2*np.pi*d)
        sin_theta = np.clip(sin_theta, -1, 1)
        doa_classical = np.rad2deg(np.arcsin(sin_theta))

        z = np.exp(1j * phase_cal)
        z_buffer.append(z)

        if len(z_buffer) > WINDOW:
            z_buffer.pop(0)

        if len(z_buffer) < WINDOW:
            continue

        z_mean = np.mean(z_buffer)

        x_mean = np.real(z_mean)
        y_mean = np.imag(z_mean)

        norm = np.sqrt(x_mean**2 + y_mean**2) + 1e-8
        x_mean /= norm
        y_mean /= norm

        signal_power = np.abs(tone0)**2 + np.abs(tone1)**2
        total_power = np.sum(np.abs(X0)**2) + np.sum(np.abs(X1)**2)
        noise_power = total_power - signal_power

        snr = signal_power / (noise_power + 1e-8)
        snr = snr / (snr + 1)

        R = np.abs(z_mean)
        circ_var = 1 - R

        features = torch.tensor([[x_mean, y_mean, snr, circ_var]], dtype=torch.float32)

        with torch.no_grad():
            pred = model(features)
            pred = pred / torch.sqrt(pred[:,0]**2 + pred[:,1]**2 + 1e-8).unsqueeze(1)
            doa_ml = torch.rad2deg(torch.atan2(pred[:,1], pred[:,0])).item()

        doa_ml = np.clip(doa_ml, -90, 90)

        err_classical = min(abs(doa_classical - ground_truth), 360 - abs(doa_classical - ground_truth))
        err_ml = min(abs(doa_ml - ground_truth), 360 - abs(doa_ml - ground_truth))

        current_time = time.time() - log_start

        if current_time <= LOG_TIME:
            writer.writerow([
                session_id,
                ground_truth,
                current_time,
                phase_raw_deg,
                phase_cal_deg,
                np.real(tone0), np.imag(tone0),
                np.real(tone1), np.imag(tone1),
                snr,
                circ_var,
                doa_classical,
                doa_ml,
                err_classical,
                err_ml
            ])
        else:
            f.close()
            print("\n=== LOGGING COMPLETE ===")
            print(f"Saved to {LOG_FILE}")
            plt.ioff()
            plt.close(fig)
            break

        theta_rad = np.deg2rad(doa_ml)
        line.set_data([theta_rad, theta_rad], [0, 1])

        ax.set_title(
            f"GT: {ground_truth:.1f}°\n"
            f"ML: {doa_ml:.2f}° | CL: {doa_classical:.2f}°\n"
            f"Err ML: {err_ml:.2f}° | Err CL: {err_classical:.2f}°"
        )

        plt.pause(0.01)