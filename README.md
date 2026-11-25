# FP Viewer

Offline desktop viewer and analysis tool for **WaveSurfer** fiber-photometry (FP) recordings synchronized with **TwoCamera** videos (`.avi` / `.mp4`) and **Harp** behavioral/session logs.

> **Version:** 1.10.0 · **Python:** 3.10 (`rig` conda environment) · For architecture invariants and the detailed update history, see [`AGENTS.md`](AGENTS.md).

## Quick Start

1. Launch the viewer by double-clicking **`run_fp_viewer.bat`** (or running `python -m fp_viewer` with the `rig` Python interpreter). To launch directly into the isolated FP-only multi-drug & multi-mouse infusion workspace, double-click **`run_infusion_comparison.bat`** (or run `python -m fp_viewer --mode infusion`).
2. Use the top-right mode switcher (**Recording Preview** | **Infusion Multi-Comparison**) at any time to toggle between single-recording synchronized preview and multi-animal infusion comparisons.
3. In **Recording Preview**: select a WaveSurfer `.h5` file or data folder (default root: `MTH171`). Matching TwoCamera session folders are discovered automatically—including across separate `Data\Wavesurfer\...` and `Data\Videos\...` directories—when recording timestamps uniquely overlap. Click **Load / Apply parameters**, then use **Play**, the time slider, or click any plot to seek both cameras and the playback cursor.
4. In **Infusion Multi-Comparison**: click **Add H5…** or **Scan folder…** (or **Load list…** for a saved `.json` dataset), verify or edit **Mouse** and **Drug** tags, optionally pick a **Reference / Control** drug (e.g., `Saline`), and click **Run comparison**. Switch between **Within-Mouse Comparison** and **Across-Mice Comparison** (`Mean ± SEM`, optional individual mouse traces, and paired `Drug − Reference` subtraction).

## Key Features

- **Dual-Color Quadrature Demodulation:** Independent **Red FP** (default `531 Hz`, channel 5) and optional **Green FP** (default `331 Hz`, channel 6) demodulation with forward/backward Butterworth low-pass filtering (`10 Hz`) and polyphase downsampling (`100 Hz`), keeping original `.h5`, video, and `.csv` files strictly read-only.
- **Pulse-Based Synchronization:** Aligns WaveSurfer alignment edges against `DO3Pulses.csv` via an affine clock fit (supporting multi-pulse and width-verified 1–2 pulse sessions) with manual offset/drift override and timestamp-based dual-camera playback.
- **Isolated Infusion Multi-Comparison Workspace (`--mode infusion`):** FP-only workspace (no video panes or non-FP channels) supporting arbitrary numbers of mice and drugs aligned to infusion onset (`t = 0`), hierarchical within-mouse sweep averaging, across-mice `Mean ± SEM` bands, paired within-mouse `Drug − Reference` subtraction, both whole-sweep bleaching (`Double exp + offset`, `Linear fit`, `Constant baseline mean`) and multi-infusion epoch workflows, non-refitting **Trace** switching (**Smoothed** / **Before smoothing** / **Overlay both**), Fit QC inspection, bounded sweep caching, and saveable `.json` dataset lists.
- **Recording Preview Tabs:**
  - **Recording overview:** Full-sweep demodulated FP, syringe pulses, Harp/native piezo trace, and selectable native-rate channels.
  - **WaveSurfer channels:** Multi-channel native-rate viewer (e.g., `Vm`, `LFP`) with background H5 reads and min/max peak preservation when zoomed out.
  - **Reward average + first lick:** Event-aligned `ΔF/F₀ (%)` or `Z-score` averages with SEM shading and native-sample first-lick latency histograms (`P0Pulses.csv`, alignment pulses, or syringe pulses).
  - **Tone-aligned FP:** Mean `ΔF/F₀` ± SEM grouped by sound ID (`10` = 5.6 kHz, `11` = 11 kHz) from `Trials.csv`.
  - **Lick-aligned FP & QC:** Unified side-by-side workspace combining reward first-lick and voluntary bout-start `Mean ± SEM` averages (left) with event-by-event native-sample QC inspection and synchronized video playback (right). Supports per-event exclusion from lick averages (and optionally reward averages for reward trials) plus free-text QC notes, auto-saved locally per recording/sweep (`lick_qc_notes.json`, leaving original data read-only) and exported to `lick_events.csv`, `reward_trials.csv`, and `metadata.json`.
  - **Infusion bleaching:** Single-sweep baseline-extrapolated bleaching fits (`Double exp + offset`, `Linear fit`, or `Constant baseline mean`).
- **Exports:**
  - **Full bundle:** **Export CSV + plot + metadata** writes timestamped CSVs, summary PNGs, and `metadata.json` provenance under `exports/`.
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
