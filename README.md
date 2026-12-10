# FP Viewer

Offline desktop viewer and analysis tool for **WaveSurfer** fiber-photometry (FP) recordings synchronized with **TwoCamera** videos (`.avi` / `.mp4`) and **Harp** behavioral/session logs.

> **Version:** 1.15.0 · **Python:** 3.10 (`rig` conda environment) · For architecture invariants and the detailed update history, see [`AGENTS.md`](AGENTS.md).

## Quick Start

1. Launch the viewer by double-clicking **`run_fp_viewer.bat`** (or running `python -m fp_viewer` with the `rig` Python interpreter). Launch directly into multi-mouse modes via **`run_infusion_comparison.bat`** (`--mode infusion`) or **`run_gonogo_comparison.bat`** (`--mode gonogo`).
2. Use the top-right mode switcher (**Recording Preview** | **Infusion Multi-Comparison** | **Go/NoGo Multi-Comparison**) at any time to toggle between single-recording synchronized preview and multi-session/multi-mouse comparisons.
3. In **Recording Preview**: select a WaveSurfer `.h5` file or data folder (default root: `MTH171`). Matching TwoCamera session folders are discovered automatically—including across separate `Data\Wavesurfer\...`, `Data\Videos\...`, `Data\Go_NoGo\...`, and `Data\Aud_response\...` directories—when recording timestamps uniquely overlap. Click **Load / Apply parameters**, then use **Play**, the time slider, or click any plot to seek both cameras and the playback cursor.
4. In **Infusion Multi-Comparison**: click **Add H5…** or **Scan folder…** (or **Load list…** for a saved `.json` dataset), verify or edit **Mouse** and **Drug** tags, optionally pick a **Reference / Control** drug (e.g., `Saline`) and optionally enable **Detrend with control double exp** (fits full-sweep double exponential on each mouse's control sweep to detrend other treatments in the same mouse), and click **Run comparison**. Switch between **Within-Mouse Comparison** and **Across-Mice Comparison** (`Mean ± SEM`, optional individual mouse traces, and paired `Drug − Reference` subtraction).
5. In **Go/NoGo Multi-Comparison**: click **Add H5…** or **Scan folder…** (which auto-pairs matching `Data\Go_NoGo` sessions by timestamp overlap and pre-fills **Mouse** and **Phase**), adjust session folders with **Set session…** if needed, and click **Run Go/NoGo comparison** to inspect **Hit**, **Miss**, **False Alarm**, **Correct Rejection** (all aligned to tone onset), **Reward Delivery** (Harp TTL + piezo ≥ threshold), **Random Reward** (first native piezo lick ≥ threshold after a `ManualReward` delivery), and **Voluntary Licking** averages within and across mice.

## Key Features

- **Dual-Color Quadrature Demodulation & Interleaved TTL Extraction:** Independent **Red FP** (carrier default `531 Hz`, channel 5) and **Green FP** (carrier default `331 Hz`, channel 6) checkboxes let you run **Green-only**, **Red-only**, or **Dual** recordings in either **Carrier demodulation** mode (forward/backward Butterworth low-pass `10 Hz`, polyphase resampling `100 Hz`) or **Interleaved TTL** mode (uses the WaveSurfer AO pulse schedule directly on the FP channels by default — `20 ms` / `50 Hz` period, `5 ms` / `25%` pulse width, `0 ms` Green delay, `10 ms` Red delay, `2.0 ms` rise skip, `3.0 ms` ON average, plus **Read H5 timing** from `StimulusLibrary`, optional external TTL AI channels, and configurable dark-cycle measurement and subtraction when all active LEDs are OFF). **Exp bleach detrend (events)** (enabled by default) fits a whole-sweep non-increasing double-exponential + offset curve (`A1·e^(-t/τ1) + A2·e^(-t/τ2) + C`) and detrends FP multiplicatively before Reward, Tone, and Lick alignment. Original `.h5`, video, and `.csv` files remain strictly read-only.
- **Pulse-Based Synchronization:** Aligns WaveSurfer alignment edges against `DO3Pulses.csv` via an affine clock fit (`align_sweep`, supporting exact matches, width-verified 1–2 pulse sessions, and unique contiguous subsequence matches when WaveSurfer or TwoCamera captures extra leading/trailing pulses) with manual offset/drift override and timestamp-based dual-camera playback.
- **Go/NoGo Multi-Comparison Workspace (`--mode gonogo`):** Dedicated multi-session / multi-mouse comparison mode aligned to **Hit**, **Miss**, **False Alarm**, **Correct Rejection** (strictly aligned to tone onset), **Reward Delivery** (Harp TTL reward delivery pulses confirmed by `piezo >= threshold`), **Random Reward** (aligned to the first native piezo sample `>= threshold` following each `ManualReward` delivery in `GoTone_StateTransitions.csv` before the next reward or `post_s`), and **Voluntary Licking** (`PiezoTrace.csv` upward-crossing bout detector excluding task/reward window overlaps). Features automatic Go/NoGo session pairing, **Within-Mouse** and **Across-Mice** (`Mean ± SEM`, `n` = mice) tabs, **Overlay** / **Split panels** layouts, `ΔF/F₀ (%)` / `Z-score`, optional smoothing & **Trace** display switching, bounded sweep caching, `.json` dataset save/load, and full CSV/PNG/JSON exports (`cohort_randomreward.csv`, `random_rewards_included` in `entry_diagnostics.csv`).
- **Isolated Infusion Multi-Comparison Workspace (`--mode infusion`):** FP-only workspace (no video panes or non-FP channels) supporting arbitrary numbers of mice and drugs aligned to infusion onset (`t = 0`), hierarchical within-mouse sweep averaging, across-mice `Mean ± SEM` bands, paired within-mouse `Drug − Reference` subtraction, both whole-sweep bleaching (`Double exp + offset`, `Linear fit`, `Constant baseline mean`) and multi-infusion epoch workflows, optional **Detrend with control double exp** (fits full-sweep `Double exp + offset` on each mouse's **Reference / Control** sweep(s), transfers along infusion-aligned time, scales to each treatment's pre-infusion baseline using either **Proportional (`α·B`)** or **Constrained affine (`a·B + c`, `a ≥ 0`, asymptote `≥ 0`)**, and excludes mice missing a valid control sweep), a **Control Fit (Step 3)** inspection tab displaying each mouse's pre-infusion `F_drug(t)` vs. `B(t)` scatter, side-by-side Proportional vs. Constrained affine regression lines, full-sweep baseline projections, and copyable fitted equations, non-refitting **Trace** switching (**Smoothed** / **Before smoothing** / **Overlay both**), Fit QC inspection, bounded sweep caching, and saveable `.json` dataset lists.
- **Recording Preview Tabs:**
  - **Recording overview:** Full-sweep extracted FP with dashed whole-sweep **Bleach fit** curve overlay when **Exp bleach detrend (events)** is enabled (plus optional per-cycle **Dark** background trace in Interleaved TTL mode), syringe pulses, Harp/native piezo trace, and selectable native-rate channels.
  - **WaveSurfer channels:** Multi-channel native-rate viewer (e.g., `Vm`, `LFP`, `FP_Red_Sig`, `FP_Green_Sig`) with background H5 reads and min/max peak preservation when zoomed out. In **Interleaved TTL** mode, zooming in (≤80 cycles, or clicking **Zoom to TTL cycles**) overlays shaded **ON avg** and **Dark avg** windows alongside solid horizontal bars showing each cycle's calculated ON and dark mean values directly on the raw pulse waveform for quick visual QC.
  - **Reward average + first lick:** Event-aligned `ΔF/F₀ (%)` or `Z-score` averages with SEM shading and native-sample first-lick latency histograms (`P0Pulses.csv`, alignment pulses, or syringe pulses).
  - **Tone-aligned FP:** Independent `ΔF/F₀ (%)` or `Z-score` mean ± SEM grouped by sound ID (`10` = 5.6 kHz, `11` = 11 kHz) from `Trials.csv`.
  - **Lick-aligned FP & QC:** Unified side-by-side workspace combining reward first-lick and voluntary bout-start `Mean ± SEM` averages (left, with its own independent `ΔF/F₀ (%)` or `Z-score` option) with event-by-event native-sample QC inspection and synchronized video playback (right). Supports per-event exclusion from lick averages (and optionally reward averages for reward trials) plus free-text QC notes, auto-saved locally per recording/sweep (`lick_qc_notes.json`, leaving original data read-only) and exported to `lick_events.csv`, `reward_trials.csv`, and `metadata.json`.
  - **Infusion bleaching:** Single-sweep baseline-extrapolated bleaching fits (`Double exp + offset`, `Linear fit`, or `Constant baseline mean`) with independent `ΔF/F₀ (%)` or `Z-score` display.
  - **Go/NoGo:** Single-session behavioral FP alignment across **Hit**, **Miss**, **False Alarm**, **Correct Rejection** (aligned to tone onset), **Reward Delivery** (Harp TTL + `piezo >= threshold`), **Random Reward** (`ManualReward` in `GoTone_StateTransitions.csv` aligned to first `piezo >= threshold` lick before the next reward or `post_s`), and **Voluntary Licking** (`PiezoTrace.csv` bouts outside task/reward windows) with **Overlay** / **Split panels** layouts, behavioral performance summary (`Hit%`, `FA%`, `d'`), and full CSV/PNG/JSON exports (`gonogo_random_rewards.csv`, `gonogo_randomreward_average.csv`).
- **Exports:**
  - **Full bundle:** **Export CSV + plot + metadata** writes timestamped CSVs (`processed.csv` / `processed_green.csv`, including `raw_on,dark_mean,dark_sd` in Interleaved TTL mode), summary PNGs, and `metadata.json` provenance (including TTL pulse and dark-noise diagnostics) under `exports/`.
  - **Figure right-click export:** Right-click any plot canvas to export `Entire Scene`, individual plots, or `ViewBox`es as **SVG**, **PNG/image**, **CSV**, **HDF5**, or a **Matplotlib** window.

## Environment & Verification

Run commands from the repository root using the `rig` interpreter (`C:\Users\sippylab\anaconda3\envs\rig\python.exe`, overridable via `RIG_PYTHON`):

```bash
# Launch application
python -m fp_viewer

# Run unit & GUI test suite
python -m pytest -q

# Verify real recordings (read-only)
python -m fp_viewer.verify MTH171
```

If SciPy needs reinstalling in `rig`, install without upgrading existing rig packages:

```bash
python -m pip install --no-deps -r requirements.txt
```

## Documentation

- [`AGENTS.md`](AGENTS.md): Project constraints, module architecture, numerical/timing invariants, and the full dated modification log (v1.0.0 – v1.8.1).
