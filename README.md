# BlueMuse to Blink

EEG blink detection pipeline using the **Muse 1 headset**. Built to experiment with raw EEG streaming and develop a real-time blink classifier —>  the data collection and streaming infrastructure here is directly usable for your EEG analysis work.

In my case it was used for work with mental signals for mental health analysis in high-performance people.

---

## What it does

Streams EEG data from the Muse headset, collects labeled blink/no-blink sessions, trains a machine learning model, and runs real-time blink detection with confidence scores.

---

## The Model

It is a simple elementary version of Supervised learning using specifically a **Random Forest classifier**, this is more to see the feature extraction in BCI/EEG data analysis.

- **Supervised** —> trained on labeled examples: EEG windows explicitly tagged as "blink" or "no blink"
- **Random Forest** —> trains 100 decision trees, each on a random subset of the data, then takes a majority vote across all trees to make a prediction
- **Classification** —> output is a binary label (blink = 1, no blink = 0) plus a confidence score

**What it learned from:** 6 statistical features extracted from 1-second EEG windows on the forehead channels (AF7, AF8):

| Feature | Description |
|---|---|
| Peak-to-peak amplitude | Max − min of the window |
| Standard deviation | Signal variability |
| Mean absolute value | Average signal magnitude |

These features capture the characteristic spike in signal that a blink produces on forehead electrodes.

---

## Headset and Data Format

- **Device:** Muse 1 (InteraXon)
- **Streamed via:** BlueMuse (Windows) over LSL (Lab Streaming Layer)
- **Channels:** TP9, AF7, AF8, TP10
- **Sampling rate:** 256 Hz
- **Format:** 4-channel numpy arrays per sample

For your pipeline: the raw EEG coming out of the LSL stream is what your data cleaning and analysis code will receive.

---


---

## Getting Connected

This project uses **BlueMuse** on Windows to stream EEG data from the Muse headset over LSL.

### Quick Start

1. **Download** [BlueMuse 2.4.0.0](https://github.com/kowalej/BlueMuse/releases) and extract the zip.
2. **Enable Developer Mode** — `Settings → Update & Security → For developers → Developer mode`.
3. **Open PowerShell as Administrator**, navigate to the extracted folder, and run:
   ```powershell
   Set-ExecutionPolicy Bypass -Scope Process
   Unblock-File -Path ".\Add-AppDevPackage.ps1"
   .\Add-AppDevPackage.ps1
   ```
4. **Launch BlueMuse**, turn on your Muse headset, and hit **Start Streaming**. and DONE.
5. **Run any script** in this repo ->  it picks up the LSL stream automatically.

> For detailed troubleshooting (execution policy errors, developer license issues, etc.), see [`docs/BlueMuse_Windows_PowerShell_Install.md`](docs/BlueMuse_Windows_PowerShell_Install.md).

## Pipeline

```
1_collect_blinks.py     →   raw EEG pickle files (blink + no-blink sessions)
2_train_blinkmodel.py   →   trained Random Forest model (.pkl)
3_realtime_blink_inference.py  →  live predictions from Muse stream
```

### Stage 1 — Data Collection
`mlblink_detect/scripts/1_collect_blinks.py`

Connects to the Muse via LSL and records two 30-second sessions:
- **Blink phase:** user blinks repeatedly
- **Baseline phase:** user stays still, no blinking

Output saved to `mlblink_detect/data/raw/` as pickle files.

### Stage 2 — Training
`mlblink_detect/scripts/2_train_blinkmodel.py`

Loads pickle files, extracts features from overlapping 1-second windows (50% overlap), trains the Random Forest, and saves the model to `mlblink_detect/models/`. Supports single-user or multi-user training.

### Stage 3 — Real-time Inference
`mlblink_detect/scripts/3_realtime_blink_inference.py`

Loads a trained model and runs live predictions on the incoming Muse stream. Maintains a rolling 256-sample buffer and outputs a confidence score per window.

---

