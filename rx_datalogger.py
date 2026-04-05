import numpy as np
import uhd
import time
import csv

# =============================
# PARAMETERS
# =============================
FS = 1e6
FC = 833e6        # Updated frequency
RX_GAIN = 40
NSAMPS = 4096
SERIAL = "serial=31171D2"

TONE_FREQ = 100e3   # baseband tone

RUN_TIME = 6*60  # 1 hr

# =============================
# EXPERIMENT NAME
# =============================
ANGLE =-70

experiment_name = f"phase_calibration_{ANGLE}deg_6min"
csv_file = f"{experiment_name}.csv"

# =============================
# CREATE RX USRP
# =============================
usrp = uhd.usrp.MultiUSRP(SERIAL)

usrp.set_clock_source("external")
usrp.set_time_source("external")

usrp.set_time_unknown_pps(uhd.types.TimeSpec(0.0))

usrp.set_rx_rate(FS)
usrp.set_rx_freq(FC, 0)
usrp.set_rx_freq(FC, 1)

usrp.set_rx_gain(RX_GAIN, 0)
usrp.set_rx_gain(RX_GAIN, 1)

usrp.set_rx_antenna("RX2", 0)
usrp.set_rx_antenna("RX2", 1)

time.sleep(0.2)

# =============================
# RX STREAM
# =============================
rx_args = uhd.usrp.StreamArgs("fc32", "sc16")
rx_args.channels = [0,1]

rx_streamer = usrp.get_rx_stream(rx_args)

rx_buffer = np.zeros((2, NSAMPS), dtype=np.complex64)
metadata = uhd.types.RXMetadata()

# =============================
# START STREAM
# =============================
cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
cmd.stream_now = False
cmd.time_spec = usrp.get_time_now() + uhd.types.TimeSpec(0.1)

rx_streamer.issue_stream_cmd(cmd)

# flush initial samples
for _ in range(5):
    rx_streamer.recv(rx_buffer, metadata)

print("Starting 1-hour phase calibration measurement")
print(f"Saving to {csv_file}")

# =============================
# CSV SETUP
# =============================
f = open(csv_file, "w", newline="")
writer = csv.writer(f)

writer.writerow([
    "time_sec",
    "phase_deg",
    "power0",
    "power1",
    "snr0",
    "snr1"
])

start_time = time.time()
snapshot = 0

# =============================
# PRECOMPUTE
# =============================
freq_bin = int(TONE_FREQ * NSAMPS / FS)
window = np.hanning(NSAMPS)

phase_history = []

# =============================
# DATA COLLECTION
# =============================
while True:

    rx_streamer.recv(rx_buffer, metadata)

    # Metadata error check
    if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
        print("RX Error:", metadata.strerror())
        continue

    x0 = rx_buffer[0]
    x1 = rx_buffer[1]

    # =============================
    # DC REMOVAL
    # =============================
    x0 = x0 - np.mean(x0)
    x1 = x1 - np.mean(x1)

    # =============================
    # POWER CHECK
    # =============================
    p0 = np.mean(np.abs(x0)**2)
    p1 = np.mean(np.abs(x1)**2)

    if p0 < 1e-12 or p1 < 1e-12:
        continue

    # =============================
    # WINDOWING
    # =============================
    x0_w = x0 * window
    x1_w = x1 * window

    # =============================
    # FFT
    # =============================
    X0 = np.fft.fft(x0_w)
    X1 = np.fft.fft(x1_w)

    tone0 = X0[freq_bin]
    tone1 = X1[freq_bin]

    # =============================
    # PHASE (UNWRAPPED)
    # =============================
    phase_raw = np.angle(tone1 * np.conj(tone0))
    phase_history.append(phase_raw)

    # limit memory growth
    if len(phase_history) > 10000:
        phase_history = phase_history[-5000:]

    phase_unwrapped = np.unwrap(phase_history)
    phase = phase_unwrapped[-1] * 180 / np.pi

    # =============================
    # SNR (CORRECT)
    # =============================
    signal_power0 = np.abs(tone0)**2
    signal_power1 = np.abs(tone1)**2

    total_power0 = np.sum(np.abs(X0)**2)
    total_power1 = np.sum(np.abs(X1)**2)

    noise_power0 = total_power0 - signal_power0
    noise_power1 = total_power1 - signal_power1

    snr0 = signal_power0 / (noise_power0 + 1e-12)
    snr1 = signal_power1 / (noise_power1 + 1e-12)

    # =============================
    # LOGGING
    # =============================
    t = time.time() - start_time

    writer.writerow([
        t,
        phase,
        p0,
        p1,
        snr0,
        snr1
    ])

    snapshot += 1

    if snapshot % 200 == 0:
        print(f"Time {t/3600:.2f} hr | Phase {phase:.2f} deg")

    if snapshot % 500 == 0:
        f.flush()

    if t >= RUN_TIME:
        break

# =============================
# STOP STREAM
# =============================
cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
rx_streamer.issue_stream_cmd(cmd)

f.close()

print("\n============================")
print("CALIBRATION COMPLETE")
print(f"File: {csv_file}")
print("============================")