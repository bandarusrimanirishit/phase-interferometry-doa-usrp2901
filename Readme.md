# Experimental Phase-Interferometry Direction-of-Arrival Estimation Using Coherent Software Defined Radios

**Circular Statistical Analysis of Phase Stability and Live Performance Evaluation**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains **all datasets, processing scripts, analysis code, and the complete real-time pipeline** for the paper:

> **"Experimental Phase-Interferometry Direction-of-Arrival Estimation Using Coherent Software Defined Radios: Circular Statistical Analysis of Phase Stability and Live Performance Evaluation"**

**Authors:**  
Bandaru Srimani Rishit¹, Subbarao Boddu² (Senior Member, IEEE), Prabhu Chandhar³ (Member, IEEE)  
¹²Department of Electrical and Computer Engineering, Mahindra University, Hyderabad, Telangana, India  
³Chandhar Research Labs Pvt. Ltd., Mayiladuthurai, Tamil Nadu, India

The project demonstrates a practical **phase-interferometry DOA system** using **two coherent NI USRP-2901 SDRs** tightly synchronized with a GPS-disciplined OctoClock.  
Key highlights:
- Fifteen six-minute offline recordings at ground-truth angles from -70° to +70° (10° steps)
- Circular statistical analysis performed on **raw (uncalibrated) phase differences**
- High phase stability (R ≥ 0.95 for 14 out of 15 angles)
- Classical interferometry and lightweight neural-network DOA estimators
- Fully functional real-time live streaming pipeline with polar plot visualization

## Hardware Requirements

- 2 × NI USRP-2901 (one transmitter, one dual-channel receiver)
- GPS-disciplined OctoClock (CDA-2990)
- 2 × Netboon 9 dBi directional patch antennas spaced **exactly 18 cm** (λ/2 at 833 MHz)
- Standard laptop with USB 3.0 port

**Operating frequency:** 833 MHz carrier + 100 kHz baseband tone

## Repository Structure

```
phase-interferometry-doa-usrp2901/
├── data/                    # 15 raw CSV recordings (one per ground-truth angle)
├── scripts/
│   ├── tx.py                # Transmitter script (continuous tone)
│   ├── rx_offline.py        # Six-minute offline recordings
│   ├── rx_live.py           # Real-time DOA estimation + polar plot
│   ├── analysis.py          # Circular statistics & Table I generation
│   ├── train_nn.py          # Neural network training (150 epochs)
│   └── utils.py             # Helper functions
├── model/
│   └── model.pth            # Trained SimpleModel weights
├── results/                 # Generated figures (R vs angle, live DOA plots, etc.)
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Reproduce the Experiments

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Offline Recordings & Analysis
```bash
# Run offline recordings
python scripts/rx_offline.py

# Generate circular statistics (Table I)
python scripts/analysis.py
```

### 3. Train the Neural Network
```bash
python scripts/train_nn.py
```

### 4. Real-Time Live DOA Estimation
```bash
python scripts/rx_live.py
```

**Important notes:**
- All scripts use external clock and time source (`set_clock_source("external")` and `set_time_source("external")`).
- Perform one-time phase calibration at 0° before live operation.
- Ensure GPS lock on the OctoClock before starting any experiment.

## Citation

If you use this repository in your research, please cite our paper:

```bibtex
@inproceedings{rishit2024phaseinterferometry,
  title     = {Experimental Phase-Interferometry Direction-of-Arrival Estimation Using Coherent Software Defined Radios: Circular Statistical Analysis of Phase Stability and Live Performance Evaluation},
  author    = {Bandaru Srimani Rishit and Subbarao Boddu and Prabhu Chandhar},
  year      = {2024},
  note      = {To appear in [Conference/Journal]}
}
```

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

## Contact

- **Bandaru Srimani Rishit** — se23uece007@mahindrauniversity.edu.in
- **Subbarao Boddu** — Mahindra University
- **Prabhu Chandhar** — Chandhar Research Labs

For questions, issues, or collaboration, please open an Issue on this repository.

---

**Made openly available to support reproducible research in SDR-based direction-of-arrival systems.**
