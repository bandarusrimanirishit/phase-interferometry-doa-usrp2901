# Phase-Interferometry based Direction-of-Arrival Estimation Using Coherent Software Defined Radios

**Circular Statistical Analysis of Phase Stability and Live Performance Evaluation**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![NI-USRP](https://img.shields.io/badge/Hardware-NI%20USRP%202901-green.svg)](https://www.ni.com/en-us/products/software/usrp.html)

## Overview

![Bench View](images/bench_view.jpg)
*Figure: Bench view of the USRP 2901 radios and synchronization setup.*

This repository contains **all datasets, processing scripts, analysis code, and the complete real-time pipeline** for experimental direction-of-arrival (DOA) estimation using phase interferometry with coherent software-defined radios.

### Key Highlights

- **Hardware**: Two coherent **NI USRP-2901** radios tightly synchronized via a GPS-disciplined OctoClock
- **Antenna Array**: Two-element linear array with 9 dBi directional patch antennas, spaced λ/2 (18 cm) at 833 MHz
- **Dataset**: 15 six-minute offline recordings at ground-truth angles from -70° to +70° (10° steps)
- **Phase Stability**: High phase stability demonstrated via circular statistics (R ≥ 0.95 for 14/15 angles)
- **Estimators**: Classical phase interferometry and lightweight neural network (4-16-16-2 feedforward model)
- **Real-Time**: Fully functional live streaming pipeline with real-time DOA estimation and polar plot visualization

### Paper Contributions

1. **Comprehensive Offline Analysis**: Circular statistical analysis on raw (uncalibrated) phase differences using:
   - Resultant vector length (R) for phase stability quantification
   - Circular variance and circular mean
   - Kernel density estimation (KDE) for multipath detection

2. **Real-Time Performance Evaluation**: Direct comparison between offline and live performance:
   - Classical interferometry: MAE = 2.32° near broadside, degrading at wide angles
   - Neural network: 1.08° MAE on held-out offline data, but degradation during live streaming due to distribution shift

3. **Practical Insights**: 
   - Synchronization critical for reliable phase measurements
   - Angle-dependent SNR degradation from directional antennas
   - Machine learning distribution shift between averaged features and raw real-time samples
   - Multipath effects quantified via KDE peak counting

---

## Hardware Requirements

![Lab Overview](images/lab_overview.jpg)
*Figure: Overview of the USRP testbed in the lab environment.*

![Setup 1](images/setup_image_1.jpeg)
![Setup 2](images/setup_image_2.jpeg)
*Figure: Additional views of the equipment setup.*

### Essential Components

- **2 × NI USRP-2901** (one transmitter, one dual-channel receiver)
  - AD9364 RF transceiver, 12-bit DACs
  - USB 3.0 interface
  - TX gain range: 0–89.75 dB (0.25 dB steps)
  - RX gain range: 0–77 dB (0.25 dB steps)

- **GPS-disciplined OctoClock (Clock Distribution Accessory-2990)**
  - Provides 10 MHz reference clock and PPS (Pulse Per Second) signal
  - Ensures tight synchronization between transmitter and receiver

- **2 × Netboon 9 dBi Directional Patch Antennas**
  - Mounted on wall, spaced **exactly 18 cm** (λ/2 at 833 MHz)
  - Frequency coverage: 800–900 MHz
  - Directivity: ±90° horizontal, ±60° vertical

  ![Antenna Closeup](images/antenna_closeup.jpg)

- **Standard Laptop**
  - USB 3.0 port (for USRP connection)
  - Linux/Windows with Python 3.8+
  - UHD (USRP Hardware Driver) installed

### Operating Parameters

| Parameter | Value |
|-----------|-------|
| Carrier Frequency | 833 MHz |
| Baseband Tone Offset | 100 kHz |
| Sampling Rate | 1 MS/s (1 MHz) |
| Sample Block Size | 4096 samples |
| Antenna Spacing | 18 cm (λ/2) |
| TX Gain | 50 dB |
| RX Gain | 60 dB |
| Array Type | 2-element linear |

---

## Repository Structure

```
phase-interferometry-doa-usrp2901/
├── dataset/                         # Raw phase calibration CSV files
│                                    # Files: phase_calibration_<angle>deg_<run>.csv
│
├── X_data.npy                       # Preprocessed feature matrix (samples × 4)
│                                    # Features: [cos(φ), sin(φ), SNR, circ_var]
│
├── y_data.npy                       # Target DOA labels (in degrees)
│
├── model.pth                        # Trained lightweight feedforward NN weights
│
├── doa_log.csv                      # Live streaming DOA estimation results
│                                    # Columns: session_id, ground_truth, time, 
│                                    # phase measurements, SNR, estimates & errors
│
├── SCRIPTS - PROCESSING & ANALYSIS
│   ├── preprocessing.py             # Convert raw CSV to feature vectors (X_data.npy, y_data.npy)
│   ├── phase_analyze.py             # Circular statistics computation (R, variance, KDE)
│   ├── dataset_analysis.py          # Statistical summary of datasets
│   └── validation.py                # Model validation on held-out data
│
├── SCRIPTS - REAL-TIME PIPELINE
│   ├── rx_doa_ml.py                 # Real-time DOA receiver with neural network
│   ├── train.py                     # Train lightweight feedforward model (150 epochs)
│   └── (transmitter scripts - referenced in paper)
│
├── requirements.txt                 # Python dependencies (uhd, torch, numpy, etc.)
├── Readme.md                        # This file
├── paper.tex                        # Full LaTeX manuscript
└── LICENSE                          # MIT License
```

---

## Installation

### 1. Install UHD (USRP Hardware Driver)

```bash
# Ubuntu/Debian
sudo apt-get install libuhd-dev libuhd-doc uhd-host

# Verify installation
uhd_find_devices
```

### 2. Clone Repository

```bash
git clone https://github.com/bandarusrimanirishit/phase-interferometry-doa-usrp2901.git
cd phase-interferometry-doa-usrp2901
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Requirements:**
- `numpy` — Array operations
- `scipy` — Signal processing & circular statistics
- `pandas` — CSV handling
- `torch` — Neural network training & inference
- `matplotlib` — Visualization
- `uhd` — USRP control (install via `pip install uhd` after UHD C++ library)

---

## Workflow & Usage

### Phase 1: Data Collection (Offline Recordings)

**Objective**: Collect 15 six-minute recordings at ground-truth angles from -70° to +70° (10° steps).

The paper describes the transmitter and receiver scripts that:
- Transmit a continuous narrowband tone (833 MHz carrier, 100 kHz baseband offset)
- Receive on dual channels, synchronize via OctoClock
- Log raw phase differences to CSV files

**Expected Output**: 
- `dataset/phase_calibration_<angle>deg_<run>.csv` files with columns:
  - `phase_deg` — Raw phase difference (degrees)
  - `snr0`, `snr1` — Signal-to-noise ratio per channel

---

### Phase 2: Preprocessing

Convert raw phase CSV files into feature vectors.

```bash
python preprocessing.py
```

**What it does:**
1. Loads all CSV files matching pattern `phase_calibration_*deg_*.csv`
2. Filters by SNR threshold (0.2)
3. Extracts sliding windows (size=20, stride=10)
4. Computes per-window features:
   - **x_mean, y_mean**: Normalized circular mean (cos(φ), sin(φ))
   - **snr_mean**: Average SNR per window
   - **circ_var**: Circular variance (1 - R)

**Output:**
- `X_data.npy` — Feature matrix (N_samples × 4)
- `y_data.npy` — Ground-truth DOA labels (N_samples,)

---

### Phase 3: Phase Analysis & Circular Statistics

Analyze phase stability using circular statistics (as described in the paper).

```bash
python phase_analyze.py
```

**Computes:**
- **Resultant Vector Length (R)**: Concentration of phase samples; R=1 (stable), R=0 (random)
- **Circular Variance**: 1 - R; measure of phase dispersion
- **Circular Mean**: Mean phase respecting circular nature
- **KDE Peaks**: Number of local maxima in phase distribution (indicates multipath paths)

**Output**: Summary table (e.g., Table 1 in paper):
| Angle (°) | Circ. Mean (°) | Circ. Var. | R | KDE Peaks |
|-----------|----------------|-----------|---|-----------|
| -70 | 66.26 | 0.0003 | 0.9997 | 1 |
| ... | ... | ... | ... | ... |
| 70 | 107.34 | 0.7538 | 0.2462 | 3 |

---

### Phase 4: Train Lightweight Neural Network

Train the feedforward model on preprocessed data (80% train, 20% validation).

```bash
python train.py
```

**Model Architecture:**
```
SimpleModel(
  Linear(4 → 16) + ReLU
  Linear(16 → 16) + ReLU
  Linear(16 → 2)
)
```

**Training Details:**
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Mean Squared Error (MSE) on (cos(θ), sin(θ)) targets
- **Epochs**: 150
- **Batch Size**: 256

**Output**: `model.pth` (trained weights)

---

### Phase 5: Model Validation

Evaluate trained model on validation set.

```bash
python validation.py
```

**Expected Result**: ~1.08° mean absolute error on held-out validation data (from offline averaged features)

---

### Phase 6: Real-Time DOA Estimation (Live Streaming)

Execute real-time DOA estimation with visualization.

```bash
python rx_doa_ml.py
```

**What it does:**
1. **Calibration Phase**: Performs 5 calibration runs at 0° (broadside) using median filtering
2. **Live Session Loop**:
   - Prompts for ground-truth angle
   - Streams 15 seconds of data
   - Computes per-block:
     - **Classical DOA**: Using arcsine formula with phase calibration
     - **ML-based DOA**: Using trained neural network with sliding-window features
   - Updates live polar plot showing estimated DOA
   - Logs results to `doa_log.csv`

![Live DOA Polar Plot](images/zero_degrees_compass_output.png)
*Figure: Live polar plot visualization showing estimated DOA against ground truth.*

**Log File Columns** (`doa_log.csv`):
- `session_id` — Unix timestamp of session start
- `ground_truth` — Ground-truth angle (°)
- `time` — Elapsed time within session (s)
- `phase_raw_deg`, `phase_cal_deg` — Raw and calibrated phase
- `tone0_real`, `tone0_imag` — Real/imag of FFT tone at channel 0
- `tone1_real`, `tone1_imag` — Real/imag of FFT tone at channel 1
- `snr` — Signal-to-noise ratio
- `circ_var` — Circular variance (sliding window, size=20)
- `doa_classical` — Classical interferometry estimate (°)
- `doa_ml` — Neural network estimate (°)
- `err_classical`, `err_ml` — Absolute errors vs. ground truth

---

## Results Summary

### Offline Phase Stability (Table 1: Circular Statistics)

![Resultant Vector Length vs Angle](images/Fig6_R_vs_Angle.png)
*Figure: Resultant vector length (R) and Kernel Density peaks across all measured angles.*

| Metric | Value |
|--------|-------|
| R (Resultant Vector Length) | ≥ 0.95 for 14/15 angles |
| Best Angles | -70°, -50°, 0°, 20°, 30° (R > 0.999) |
| Worst Angle | +70° (R = 0.246, low SNR + multipath) |
| Circular Variance | 0.0002–0.0494 (most angles) |
| KDE Peaks | 1–10 (indicates varying multipath) |

**Interpretation**: High R values indicate **stable, high-quality phase measurements** achieved by:
- Tight OctoClock synchronization
- FFT-based tone extraction at 100 kHz
- Hanning windowing and DC removal

### Live Hardware Performance (Table 2: Error Statistics)

![Live Estimation vs Ground Truth](images/Fig7_Live_Classical_ML_vs_GT.png)
*Figure: Real-time Classical and ML DOA estimation vs. Ground Truth.*

![Mean Absolute Error](images/Fig8_MAE_Classical_vs_ML.png)
*Figure: Mean Absolute Error (MAE) comparison across angles.*

#### Classical Interferometry
- **Near broadside (0°)**: MAE = 2.32°
- **±10° range**: MAE = 7–18°
- **±20° range**: MAE = 14–36°
- **Wide angles (±40°)**: MAE = 110°+ (severe degradation due to arcsine sensitivity & SNR)

#### Machine Learning (Lightweight NN)
- **Offline validation**: MAE = 1.08° (strong!)
- **Live streaming**: MAE = 40°–90° (poor due to distribution shift)
- **Root cause**: Model trained on averaged window features; live system processes raw instantaneous samples

**Key Finding**: Distribution shift between offline (long-window averaging) and live (instantaneous) features severely impacts ML performance.

---

## Methodology Highlights

![Geometry Setup](images/geometry_setup.png)
*Figure: Geometric setup for phase interferometry.*

### System Architecture
- **Transmitter**: Continuous narrowband tone (100 kHz baseband offset)
- **Receiver**: Dual-channel with synchronized sampling via OctoClock
- **Synchronization**: GPS-disciplined 10 MHz reference + PPS signal
- **Processing Chain**:
  1. DC removal (direct-conversion artifact)
  2. Hanning window (reduce spectral leakage)
  3. 4096-point FFT
  4. Tone extraction at 100 kHz bin
  5. Phase difference computation: Δφ = ∠(S₁ · S₀*)
  6. Calibration offset removal (one-time at 0°)
  7. Classical/ML DOA estimation

### Classical Phase Interferometry

Given phase difference Δφ between two antennas spaced d = λ/2:

$$\theta = \arcsin\left(\frac{\Delta\phi \lambda}{2\pi d}\right)$$

where:
- λ = c/f ≈ 0.36 m at 833 MHz
- d = 0.18 m (exactly λ/2)
- Unambiguous range: [-90°, 90°]

### Circular Statistics

For wrapped phase differences (periodic data):

**Resultant Vector Length (R):**
$$R = \left| \frac{1}{N} \sum_{k=1}^{N} e^{j\Delta\phi_k} \right|$$
- R=1: Perfect stability, single direction
- R=0: Random, completely scattered

**Circular Variance:**
$$\text{CircVar} = 1 - R$$

**KDE Peak Counting**: Identifies multipath paths in phase distribution

---

## Key Files Description

### Data Files
- **`X_data.npy`**: Feature matrix (shape: [N_samples, 4])
  - Features: [cos(φ), sin(φ), SNR, circular_variance]
- **`y_data.npy`**: Target angles in degrees (shape: [N_samples])
- **`model.pth`**: Trained PyTorch model weights
- **`doa_log.csv`**: Live estimation results with ground truth & errors

### Python Scripts

| Script | Purpose |
|--------|---------|
| `preprocessing.py` | Convert CSV → NPY feature matrices |
| `phase_analyze.py` | Compute circular statistics (R, variance, KDE) |
| `dataset_analysis.py` | Statistical summary of collected data |
| `train.py` | Train 150-epoch feedforward NN on 80% of data |
| `validation.py` | Validate trained model on 20% held-out data |
| `rx_doa_ml.py` | Real-time DOA receiver with NN inference |

---

## Important Notes

### Synchronization & Calibration

1. **Before every experiment**:
   - Ensure GPS lock on OctoClock (check with sensor)
   - Perform **one-time phase calibration at 0° broadside**
   - Use 5 runs with median filtering to reject outliers

2. **External Clock Configuration**:
   ```python
   usrp.set_clock_source("external")
   usrp.set_time_source("external")
   usrp.set_time_unknown_pps(uhd.types.TimeSpec(0.0))
   time.sleep(1.2)  # Wait for PLL lock
   ```

### Common Issues

| Issue | Solution |
|-------|----------|
| "ref_locked: False" | Check OctoClock GPS lock; ensure 10 MHz & PPS connected |
| UHD buffer underruns | Reduce sampling rate, close other apps, use USB 3.0 port |
| Low SNR at wide angles | Directional antennas naturally exhibit angle-dependent gain; expected behavior |
| Distribution shift in ML | Use domain adaptation techniques; retrain with raw instantaneous features |

---

## Reproducibility

All components are publicly available:
- ✅ Datasets (15 × 6-minute CSV recordings)
- ✅ Processing scripts (preprocessing, analysis)
- ✅ Training pipeline (train.py, model.pth)
- ✅ Real-time system (rx_doa_ml.py)
- ✅ Full paper (paper.tex with results & methodology)

To reproduce:
1. Install dependencies: `pip install -r requirements.txt`
2. Run preprocessing: `python preprocessing.py`
3. Train model: `python train.py`
4. Validate: `python validation.py`
5. Live streaming: `python rx_doa_ml.py`

---

## Limitations & Future Work

### Current Limitations
1. **Angle-dependent SNR**: Directional antennas cause performance degradation at wide angles
2. **Arcsine sensitivity**: Classical interferometry fails near ±90°
3. **Distribution shift**: ML model trained on averaged features struggles with raw real-time data
4. **Multipath effects**: Indoor environment introduces 3–10 KDE peaks at some angles
5. **System crashes**: Occasional UHD buffer underruns on extended sessions

### Future Improvements
1. **Dynamic confidence switching**: Use circular variance as metric to adaptively switch between classical and ML estimators
2. **Domain adaptation**: Incorporate realistic phase noise & multipath into training
3. **Larger arrays**: Use switched or phased arrays to reduce SNR degradation at wide angles
4. **Outdoor testing**: Validate in outdoor environments with reduced multipath
5. **Real-time retraining**: Update model parameters during operation to reduce distribution shift

---

## Citation

If you use this repository in your research, please cite:

```bibtex
@article{rishit2024phase,
  title     = {Experimental Phase-Interferometry Direction-of-Arrival Estimation Using Coherent Software Defined Radios: 
              Circular Statistical Analysis of Phase Stability and Live Performance Evaluation},
  author    = {Bandaru Srimani Rishit and Subbarao Boddu and Prabhu Chandhar},
  year      = {2024},
  note      = {Submitted to IEEE Conference/Journal}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## Contact

**Authors:**
- **Bandaru Srimani Rishit** — Department of Electrical and Computer Engineering, Mahindra University  
  Email: se23uece007@mahindrauniversity.edu.in

- **Subbarao Boddu** (Senior Member, IEEE) — Department of Electrical and Computer Engineering, Mahindra University  
  Email: subbarao.boddu@mahindrauniversity.edu.in

- **Prabhu Chandhar** (Member, IEEE) — Chandhar Research Labs Pvt. Ltd., Mayiladuthurai  
  Email: prabhu@chandharresearch.com

For questions, issues, or collaboration, please open an **Issue** on this repository.

---

**Made openly available to support reproducible research in coherent SDR-based direction-of-arrival systems and hybrid classical–machine learning approaches.**
