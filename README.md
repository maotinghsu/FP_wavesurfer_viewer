# FP Viewer

Offline desktop viewer and analysis tool for **WaveSurfer** fiber-photometry (FP) recordings synchronized with **TwoCamera** videos (`.avi` / `.mp4`) and **Harp** behavioral logs. Original data files are never modified.

> **Version:** 1.19.0 · **Python:** 3.10 (`rig` conda environment) · Detailed architecture & changelog: [`AGENTS.md`](AGENTS.md)

## Quick Start

Double-click a launcher from this folder (or run with the `rig` Python interpreter):

- **`run_fp_viewer.bat`** (`python -m fp_viewer`) — opens **Recording Preview**
- **`run_infusion_comparison.bat`** (`python -m fp_viewer --mode infusion`) — opens **Infusion Multi-Comparison**
- **`run_gonogo_comparison.bat`** (`python -m fp_viewer --mode gonogo`) — opens **Go/NoGo Multi-Comparison**

Use the top-right mode switcher to move between workspaces at any time.

## Workspaces & Features

### 1. Recording Preview
Single-recording FP analysis with pulse-based alignment to `DO3Pulses.csv` (automatically preferring TwoCamera's canonical B1 Harp `harp_elapsed_s` axis when available, falling back to legacy host timestamps cleanly) and synchronized dual-camera video playback (using `VideoTimestamps_cam*.csv` `harp_elapsed_s` when aligned). When `DO3` carries pure periodic markers, `DO3` edges are never misclassified as reward or sound TTLs.
- **FP extraction:** Red and/or Green channels via **Carrier demodulation** (531 / 331 Hz) or **Interleaved TTL** (WaveSurfer AO schedule or external TTL AI channels, with optional dark-cycle subtraction), plus optional **Dark-environment baseline H5** subtraction, **Post-extraction low-pass filter** (`None`, zero-phase **Butterworth** with editable order and exact −3 dB cutoff, or zero-ringing **Gaussian** with −3 dB cutoff, default `10 Hz`), and whole-sweep **Exp bleach detrend**.
- **Normalization metrics:** Select **ΔF/F₀ (%)**, **Z-score**, or **Spont. peak norm** (`ΔF/F₀ / A_spont`, rescaling each session by the mean amplitude of the top `10%` spontaneous local peaks `≥ 0.2% ΔF/F₀` in its pre-infusion or event-free `[−5, +30] s`-masked baseline, with editable thresholds and Fit QC peak overlays).
- **Analysis tabs:**
  - **Recording overview** & **WaveSurfer channels** (native-rate traces + TTL ON/dark QC overlay)
  - **Reward average + first lick**, **Tone-aligned FP**, and **Lick-aligned FP & QC** (per-event exclusion & video sync)
  - **Infusion bleaching**, **Go/NoGo** (Hit / Miss / FA / CR, Reward, Random Reward, Voluntary Licking), and **Multiple infusions** (syringe-aligned, default `−60 s` to `+600 s`, overlap allowed)

### 2. Infusion Multi-Comparison (`--mode infusion`)
FP-only multi-mouse and multi-drug comparison aligned to syringe infusion onset (`t = 0`).
- **Control bleaching detrending:** Fits a full-sweep double-exponential curve `B(t)` on each mouse's **Reference / Control** sweep (e.g., `Saline`), aligns `B(t)` at **WaveSurfer onset (`t = 0`)** (default, for recordings with different infusion delays) or **1st infusion onset**, and scales via **Proportional (`α·B`)** or **Constrained affine (`a·B + c`)** over the selected baseline (**Auto pre-infusion**, **Before 1st infusion (rel)**, or **Manual sweep time**, e.g., `0–600 s`).
- **Views:** **Within-Mouse Comparison**, **Across-Mice Comparison** (`Mean ± SEM`, individual mice, paired `Drug − Reference`), and **Control Fit (Step 3)** scatter, projection, and equation inspection.
- Supports saveable `.json` dataset lists, non-refitting smoothed/raw trace switching, and optional **Dark-environment baseline H5** subtraction.

### 3. Go/NoGo Multi-Comparison (`--mode gonogo`)
Multi-session / multi-mouse behavioral FP comparison with automatic `Data\Go_NoGo` session pairing across **Hit**, **Miss**, **False Alarm**, **Correct Rejection**, **Reward Delivery**, **Random Reward**, and **Voluntary Licking** (within-mouse and across-mice `Mean ± SEM`).

### Exports
- **Bundle export:** Writes timestamped CSVs, summary PNGs, and `metadata.json` provenance under `exports/`.
- **Figure export:** Right-click any plot canvas to export as **SVG**, **PNG**, **CSV**, **HDF5**, or **Matplotlib**.

## Environment & Testing

Run from the repository root using `C:\Users\sippylab\anaconda3\envs\rig\python.exe` (overridable via `RIG_PYTHON`):

```bash
python -m fp_viewer                  # Launch application
python -m pytest -q                  # Run unit & GUI tests
python -m fp_viewer.verify MTH171    # Read-only real-recording verification
```

To reinstall SciPy without upgrading existing rig packages:

```bash
python -m pip install --no-deps -r requirements.txt
```
