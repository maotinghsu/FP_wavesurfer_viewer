# FP Viewer

Offline preview of WaveSurfer fiber-photometry recordings with synchronized TwoCamera videos and Harp traces.

## Start

1. Double-click **`run_fp_viewer.bat`** in this folder.
2. Choose a WaveSurfer recording from the list. The viewer proposes a TwoCamera folder when recording times uniquely overlap. Check the displayed folder; you can select or browse another folder.
3. Click **Load / Apply parameters**. The videos and plots appear after processing.
4. Click **Play**, drag the time slider, enter a time, or click a plot to seek. Use the speed menu for slow/fast playback. Drag/wheel in plots to pan/zoom; **Fit traces** restores the full recording.

The initial data root is `MTH171`. **Data folder…** scans another folder recursively; **H5 file…** selects an individual file. Each H5 sweep is selected and processed separately. Missing videos or CSVs do not prevent FP-only viewing.

The rig's separate storage layout is supported: selecting an H5 under `Data\Wavesurfer\MTH171` also discovers session folders under `Data\Videos\MTH171`. The viewer uses the subject directory and recording time overlap, even if the H5 filename contains a different subject ID. Existing sessions beside an H5 are still included. After updating an already-open viewer, restart it, select the H5, check the proposed TwoCamera session, and click **Load / Apply parameters**.

The controls on the left scroll vertically in smaller windows. Scroll down for channel mapping, alignment details, optional raw/sync plots, exports, and diagnostics. Drag the splitters to resize the controls, videos, and plots.

The tabs below the cameras include **Recording overview**, **Reward average + first lick**, **WaveSurfer channels**, **Tone-aligned FP**, **Lick-aligned FP**, **Lick QC**, **Infusion comparison**, and **Infusion bleaching**. Restart an already-open viewer to load version **1.8.0**.

## Red and green FP

Red FP defaults to **531 Hz** on header channel **5**. For a recording with the additional green signal, check **Process green FP**, set **Green FP** in the channel mapping to its actual header position (default **6**), and keep **Green carrier = 331 Hz**. Click **Load / Apply parameters**. The viewer retains each color's independently demodulated envelope. Green processing is initially off so older five-channel recordings still load.

Use the **Red FP**, **Green FP**, **Syringe**, and **Piezo** checkboxes across **Recording overview** to show or hide the traces. Red and green visibility is independent of processing and analysis. Click **Native channels…** to select or deselect any active WaveSurfer header channel, including Vm and LFP, directly in the overview. These additional native traces share the timeline and cursor, preserve peaks, and load in the background when zoomed. Closing the selector leaves selected traces visible. Overview native selections are saved separately from the **WaveSurfer channels** tab. The overview scrolls when many plots are visible; the sidebar's raw FP and alignment options remain available.

All channel roles are editable under **Channel mapping**: alignment, syringe, red FP, green FP, Vm, LFP, and piezo. Vm/LFP mappings change their labels in the native-channel tab. **Piezo = Harp CSV** (zero) preserves the existing session trace. Selecting a positive piezo header position uses that native WaveSurfer channel instead; V, mV, and µV are converted to volts before thresholding. Native WaveSurfer piezo does not need a session-clock fit, but videos and P0 host timestamps still do. Header positions are one-based and are not NI terminal numbers. Channel names and units are listed below the mapping controls.

In the reward tab's **FP display**, choose **Red** or **Green** and **ΔF/F₀ (%)** or **Z-score**. Reward and lick-aligned averages share this selection. Selecting green requires loading the green channel first. Visibility, channel mappings, carrier frequencies, and analysis display preferences are saved locally.

## Reward average and first lick

The **Reward average + first lick** tab shows mean ΔF/F₀ with a shaded SEM band and a histogram of first-lick latencies. Defaults are **5 seconds before reward**, **10 seconds after reward**, **piezo ≥ 0.05 V**, and **0.25-second histogram bins**. Edit these controls, then click **Update reward analysis**. Window and display changes reuse the loaded envelope.

**Automatic P0 rewards** reads `P0Pulses.csv`. When P0 commands match DO3 commands within 2 ms and automatic synchronization succeeds, the corresponding measured alignment-channel NI rising edges define reward time. P0 may be a subset of the DO3 events. Otherwise, a usable clock fit maps P0 host timestamps to the WaveSurfer timeline. The displayed source identifies which method was used.

If a recording has reward pulses on the alignment channel but lacks a P0 log, explicitly select **Alignment pulses = rewards**. **Syringe pulses** is also available for infusion-triggered analysis. Automatic mode does not classify ordinary periodic alignment markers or DO2 infusion pulses as rewards. The alignment and syringe channel numbers remain editable in the sidebar.

Each reward is corrected using its own **Before reward** baseline. **Baseline** defaults to **Linear fit** (ordinary least squares extrapolated across the response) and also offers **Constant pre-event mean** (zero-slope pre-event average) and **Exponential bleach fit** (non-increasing decaying exponential fit). Selecting **Z-score** normalizes each corrected trial using its own pre-event ΔF/F₀ mean and sample SD (`ddof=1`) before averaging. A zero-variance baseline excludes the z-score while retaining valid ΔF/F₀. SEM is the sample SD across eligible trials divided by the square root of their count and requires at least two trials. Hover over the summary for exclusion counts.

First-lick detection uses the **original saved piezo voltage samples**, mapped to WaveSurfer time, rather than the interpolated/downsampled export trace. Count the first sample **at or after reward** with voltage **≥ 0.05 V**, within the post-reward window and strictly before the next reward. A piezo signal already above threshold at reward can count immediately; no additional threshold crossing or lick-shape detector is required. Each reward contributes at most one histogram count. Missing timing, incomplete coverage, and gaps before a possible first lick are marked unavailable, separately from a valid window with no lick. FP and lick eligibility are independent, and both plots show their counts. First-lick timing shares the Harp-clock preview uncertainty described below.

## Tone-aligned FP

Load the WaveSurfer sweep with its matching TwoCamera session, then open **Tone-aligned FP**. The viewer reads `Trials.csv` and displays separate mean ΔF/F₀ traces with SEM for **sound ID 10 (5.6 kHz)** and **sound ID 11 (11 kHz)**. The plots share axes and shade the 5-second playback interval. Time zero is the measured WaveSurfer edge when the sound start and stop uniquely match a DO3 pulse within 20 ms. Otherwise, a usable clock alignment maps the logged sound start to sweep time. Timing remains a preview estimate.

The defaults are 5 seconds before and 10 seconds after onset. Each completed trial uses its own pre-onset F₀ fit (selecting **Linear fit** by default, **Constant pre-event mean**, or **Exponential bleach fit**). Trials outside the selected sweep or without a complete, valid FP window are excluded. If the session log extends beyond the sweep, automatic alignment requires a unique sequence of DO3 pulses and verifies that skipped pulses fall outside the sweep. Edit the windows, FP color, or baseline model and click **Update tone analysis**. Hover over the summary for exclusion counts.

## Lick-aligned FP

Open **Lick-aligned FP** to see two event averages with SEM shading. The top plot centers on the first detected lick for each reward, using the same saved sample as the latency histogram. The lower plot centers on the first lick of each eligible voluntary bout. Both plots use the FP display and piezo threshold from **Reward average + first lick**.

The lick-centered window defaults to **1 second before** and **5 seconds after** the lick. The pre-lick portion supplies each event's bleaching fit and, when selected, its corrected z-score statistics. A voluntary bout starts at an observed upward threshold crossing after at least **1 second below threshold** by default. Piezo gaps, nonfinite voltage samples, and sweep boundaries reset the quiet period. Lick timing uses saved Harp samples mapped to WaveSurfer time and carries the same preview timing uncertainty as the reward histogram.

The viewer excludes any voluntary epoch that touches a reward's full **Before reward** through **After reward** interval, including when only the pre-lick or post-lick portion overlaps. If the recording is known to have no rewards, select **No rewards (this sweep)** in the reward tab. This choice resets when you change the recording, sweep, or session. An unavailable reward source otherwise leaves voluntary analysis unavailable.

Edit **Before lick**, **After lick**, or **Quiet before bout**, then click **Update lick analysis**. These three controls are saved locally. Changes to the shared reward settings also apply to the lick plots when you update either analysis.

## Inspect individual lick detections

Open **Lick QC** after loading or updating analysis. Choose **Reward first licks / missing** or **Voluntary bouts / excluded**, then select an event or use **Previous / Next**. The piezo trace uses the native samples used by detection. The red dot and zero line identify the exact detected sample. The gold horizontal line is the threshold, gold vertical lines mark rewards, and pale gold regions show their exclusion windows. Available red and green demodulated envelopes appear below.

The two camera panes above the tab seek to the selected event. Click either QC trace to move the black cursor and videos. **Play event** plays from the editable **Before** time through **After**, stopping at the end of that window. Defaults are 2 seconds before and 5 seconds after; these controls only change the preview. Use the shared playback speed menu for slower inspection.

Rewards without a detected lick remain selectable and center on reward time with no detection dot. Voluntary candidates excluded by reward overlap or FP eligibility remain selectable with their exclusion status. The QC window shows the original detection results, not a second detector. Change the threshold, quiet period, or analysis windows in the analysis tabs and update analysis to recalculate. Changed inputs clear stale QC traces and lick export results. Video timing retains the existing preview uncertainty, and unavailable video coverage is shown explicitly.

The reproducible `python -m fp_viewer.lick_qc_check` checks both November 6 P0 sessions and the November 9 tone-only session, including native sample markers, expected camera frame indexes, bounded playback, missing detections, explicit no-reward mode, normal/compact renders, and unchanged source files. It uses offscreen Qt and accepts explicit H5 paths.

## Infusion comparison

1. Load the drug H5 and sweep in the main viewer, then open **Infusion comparison**.
2. Click **Choose sham H5…** in the shared top bar and select the sham file and **Sweep** (or leave sham unset to inspect the drug sweep alone). Both sub-tabs share this sham selection.

### Epoch comparison

1. Choose red or green, **Baseline** (`Double exp + offset` default, `Linear fit`, or `Constant pre-event mean`), **Mode** (`Per-infusion (non-overlapping)` default, `Per-infusion (allow overlap)`, or `Cumulative (from 1st infusion)`), and enter the **Before** and **After** durations (up to **7200 s**). Defaults are **60 s** and **240 s**. Click **Update infusion comparison**.
2. Compare the condition means and SEM above. The counts show eligible events out of detected rises. Pick an event to inspect its demodulated envelope, fitted F₀, and inclusion status below. Gold shading marks the fitted baseline window.

Both sweeps use the current FP and syringe channel positions, carrier, filter, output rate, and pulse threshold. Time zero is each sweep's own native syringe rising edge. In **Per-infusion (non-overlapping)** mode, a baseline that touches the preceding infusion's response window or a response that reaches the next rise excludes that epoch; **Per-infusion (allow overlap)** keeps overlapping per-infusion epochs, and **Cumulative (from 1st infusion)** aligns once to the first usable syringe rise across long windows without re-zeroing later infusions. For long slow drug sweeps (such as methamphetamine or cocaine), **Double exp + offset** (`A₁·exp(-(t−t₀)/τ₁) + A₂·exp(-(t−t₀)/τ₂) + C`) or **Constant pre-event mean** prevents steep local linear slopes from crossing zero or inverting later responses. Review the fit and extrapolation for each event when choosing windows.

### Bleaching comparison

1. Open the **Bleaching comparison** sub-tab under **Infusion comparison**.
2. Choose the baseline **Model** (`Double exp + offset` default: `A₁·exp(-(t−t₀)/τ₁) + A₂·exp(-(t−t₀)/τ₂) + C`, `Linear fit`: standard OLS line, or `Constant baseline mean`), **FP** color (`Red` or `Green`), **Display** (`ΔF/F₀ (%)` or `Z-score`), **Baseline** (`Auto pre-infusion` up to each sweep's own first usable syringe rising edge, or `Manual start / end` in each sweep's WaveSurfer seconds), **X axis** (`From 1st infusion (s)` default so Drug and Sham align at `t = 0`, or `Sweep time (s)`), and optional **Smooth**, then click **Fit & compare**.
3. The top plot overlays the bleach-corrected Drug (crimson) and Sham (teal) traces; toggle **Show Drug − Sham** to overlay the difference trace across the shared overlapping interval without refitting. The bottom plot shows each sweep's demodulated envelope and fitted `F₀(t)` using the **Inspect fit** selector (**Drug**, **Sham**, or **Both**). Left-click either plot to seek the Drug cursor and synchronized cameras. Both sweeps require a usable syringe edge for infusion-aligned comparison; otherwise both fall back together to sweep time.

The standalone **Infusion bleaching** tab remains available for quick single-sweep fits.

## Infusion bleaching

1. Load the infusion H5 and sweep in the main viewer, then open **Infusion bleaching**.
2. Choose the baseline **Model** (`Double exp + offset` default: `A₁·exp(-(t−t₀)/τ₁) + A₂·exp(-(t−t₀)/τ₂) + C`, `Linear fit`: standard OLS line `intercept + slope·(t−t₀)`, or `Constant baseline mean`), **FP** color (`Red` or `Green`), and **Display** (`ΔF/F₀ (%)` or `Z-score`, normalized to the baseline window's own ΔF/F₀ mean and sample SD).
3. Choose **Baseline**: **Auto pre-infusion** fits from the sweep start (or optional **Start** offset, clamped inside filter edges) up to the first usable syringe rising edge; **Manual start / end** fits `[Start, End)` inside the filter margins (useful when no syringe pulse is present or to fit a custom pre-drug segment).
4. Optionally switch **X axis** between **Sweep time (s)** and **From 1st infusion (s)**, set **Smooth** (centered moving average for display only; never alters the baseline fit), and click **Fit bleaching curve**.

The top plot overlays the fitted baseline `F₀(t)` on the full demodulated FP envelope, with gold baseline shading, orange syringe pulse markers, and red filter-edge bands; the bottom plot shows the full-sweep corrected ΔF/F₀ or Z-score trace. Left-click either plot to seek the playback cursor and both cameras. Notice that extrapolating an exponential or linear fit from a short baseline over a much longer recording carries higher uncertainty when `τ` exceeds the baseline duration or an extrapolated line approaches zero.

## Selectable WaveSurfer channels

In **WaveSurfer channels**, check any combination of active header channels. Vm defaults to **channel 1** and LFP to **channel 2**, selected initially; their role mappings are editable in the sidebar. Other channels use their header names. Inactive channels are disabled. Units and count-to-voltage scaling come from the WaveSurfer header, including mV for Vm/LFP in the supplied recordings.

These are native-rate channel traces, independent of the FP output sampling rate. Zoomed-out displays preserve the minimum and maximum of each display bin so brief peaks remain visible; zooming in reads the actual samples from the H5 in a background worker. Channel plots share their time range and playback cursor. Click a channel plot to seek both cameras; use **Fit traces** to restore the full duration. Scroll within the tab when many channels are selected. Selections are saved locally.

## Editable parameters

| Control | Initial value | Meaning |
|---|---:|---|
| Red / green carrier | 531 / 331 Hz | Independent modulation frequencies used for quadrature demodulation |
| Process green FP | Off | Enable when the additional FP channel is present |
| Low-pass | 10 Hz | Fourth-order Butterworth cutoff for each mixed component |
| Output rate | 100 Hz | Target sampling rate after anti-alias filtering |
| Alignment / syringe / red FP / green FP | 3 / 4 / 5 / 6 | One-based WaveSurfer header channel positions |
| Vm / LFP / piezo | 1 / 2 / Harp CSV | Editable native-channel roles; piezo zero selects the session CSV |
| Pulse threshold | 2.5 V | Threshold for the alignment and syringe channels |

Click **Load / Apply parameters** after editing. Changing demodulation parameters recomputes the signal, and channel changes reload the necessary channels. **Cancel** stops after the active numerical or I/O step. The preview caches the current recording's envelopes.

Parameters and the data root are saved in `settings.json`. The launcher uses `C:\Users\sippylab\anaconda3\envs\rig\python.exe`; the `RIG_PYTHON` environment variable can override that path. Original recordings are opened read-only.

## Signals and formulas

The loader converts ADC counts using `AIScalingCoefficients` (coefficients in ascending polynomial order), then divides by `AIChannelScales`. Active-channel metadata determines which stored row corresponds to each header channel. These channel positions are **not NI terminal identifiers**: the example alignment channel is header position 3 / NI AI19.

The FP mean is removed before mixing. For carrier frequency `fc`:

```text
I = lowpass[(FP − mean(FP)) × cos(2πfc t)]
Q = lowpass[(FP − mean(FP)) × sin(2πfc t)]
F = 2 × sqrt(I² + Q²)
F₀(t) = intercept + slope × t
ΔF/F₀ (%) = 100 × (F − F₀) / F₀
```

Filtering uses second-order sections with forward/backward filtering (`sosfiltfilt`). Downsampling uses polyphase anti-alias filtering (`resample_poly`). For each event, ordinary least squares fits F₀ to saved envelope samples in the interval from the start of its baseline up to but excluding time zero. The same line is evaluated across the response window. Event analyses exclude incomplete or filter-edge windows, insufficient baseline samples, nonfinite FP, and nonpositive or near-zero predicted F₀.

The first and last `3 / lowpass_hz` seconds are marked as possible filter-edge regions (0.3 s with the defaults). Default FP Y-axis fitting uses samples outside those regions to keep a boundary transient from compressing the useful signal. All demodulated samples remain plotted and exported.

The overview shows full-sweep demodulated FP. Syringe intervals are detected at the original acquisition rate. The piezo plot uses saved voltage samples and shows large timing gaps as breaks. The raw-FP display preserves bin minima and maxima when zoomed out.

## Synchronization

Plot time zero is the **first recorded sample of the selected WaveSurfer sweep**. Acquisition date/time and sweep timestamps are used for session discovery, not as substitutes for pulse-based alignment.

The viewer matches channel-3 rising edges against `DO3Pulses.csv` and fits:

```text
WaveSurfer time = session time × (1 + drift_ppm / 1,000,000) + offset_seconds
```

Automatic alignment normally requires at least three corresponding pulses, matching counts, consistent intervals, a maximum fit residual no greater than 10 ms, and clock drift within 2000 ppm. For sessions with 1 or 2 pulses (such as single-infusion sweeps), automatic alignment uses width-verified matching when WaveSurfer and `DO3Pulses.csv` pulse widths agree within 20 ms (nominal 0 ppm drift for single-pulse sessions). Diagnostics show the offset, drift, and residuals. Count mismatches or uncertain fits disable synchronized video/piezo while retaining FP. Choose the correct folder or select **Manual offset / drift**, enter values, and click **Apply timing**. Switching to **Automatic pulse fit** and applying restores the measured estimate.

Random reward/infusion recordings are supported when DO3 mirrors DO2. The five irregular infusion pulses can provide the alignment; periodic or start/stop marker pulses are not required. If diagnostics say no DO3 pulse times were loaded, check the selected TwoCamera folder and its `DO3Pulses.csv` rather than changing the timing offset.

Video frame selection uses each video's (`.avi` or `.mp4`) `VideoTimestamps_camN.csv` `host_elapsed_s` column. Camera-pulse rows are never paired to frames by index: the examples contain fewer camera-pulse entries than video frames. The decoder reads frames on demand, skips intermediate frames during playback, and caps display updates below 30 fps. The 200 Hz recording is still available for precise seeking and slow playback. Outside a camera's recorded time range, its panel says so instead of holding a misleading last frame.

**Timing accuracy:** DO3 CSV entries are host command times, and video entries are host frame receipt times. `harp_elapsed_s` is a Harp clock anchored to host time when the recorder started; it has additional offset/drift uncertainty. Pulse-fit residuals describe agreement between logged commands and NI edges, not independently measured video exposure accuracy. This viewer provides a preview alignment estimate.

## Export

**Export CSV + plot + metadata** creates a new timestamped directory under `exports/`. No input files are changed or overwritten.

- `processed.csv` contains `time_s,envelope,syringe_high,piezo_v,filter_edge`. Envelope uses the FP channel's units, Boolean fields are 0 or 1, and missing values are `nan`. Event-specific corrections are exported with the corresponding analysis.
- `preview.png` shows the full-sweep envelope and piezo, with orange syringe intervals and red filter boundaries.
- `metadata.json`: paths, selected sweep, sample rates, processing parameters, units, channel names, alignment fit, full native-rate event intervals, warnings, and timing limitations.

With green enabled, the export includes **`processed_green.csv`** with the same columns and **`green_preview.png`**. JSON records each color's channel, carrier, units, and output file, plus the piezo source.

When reward analysis has been calculated, the same export also includes:

- `reward_summary.png` shows the selected FP display and the first-lick histogram.
- `reward_average.csv` contains `relative_time_s,mean_dff_percent,sem_dff_percent,n_trials`. `reward_fp_trials.csv` has one `trial_<id>_dff_percent` column per included trial.
- `reward_trials.csv` records onset, FP status, F₀ at onset, slope, fit RMSE, fit sample count, optional z-score status and statistics, first-lick latency, and lick status.
- `first_lick_histogram.csv` contains bin boundaries and trial counts.

`metadata.json` also records reward parameters, event source, formulas, and trial diagnostics. After changing reward controls, click **Update reward analysis** to include the new analysis in the export. The channel-selection tab is for native trace viewing; these extra channel traces are not added to the processed FP CSV.

When lick analysis has been calculated, the export adds these files.

- `lick_summary.png` shows the two lick-aligned averages and their SEM bands when available.
- `reward_first_lick_average.csv` and `voluntary_bout_average.csv` contain `relative_time_s,mean_dff_percent,sem_dff_percent,n_events`. SEM is `nan` for fewer than two events.
- `reward_first_lick_fp_trials.csv` and `voluntary_bout_fp_trials.csv` have one `event_<id>_dff_percent` column per included event.
- `lick_events.csv` lists native sample onsets mapped to the selected sweep, reward references and latencies where applicable, bleaching fit statistics, and inclusion or exclusion status. A blank onset indicates that no first-lick timestamp was available for that reward.

Selecting **Z-score** also adds `_average_z.csv` and `_fp_trials_z.csv` files for reward and lick groups, with separate z-score counts and trace columns.

When tone analysis is available, `tone_10_average.csv` and `tone_11_average.csv` contain separate means, SEMs, and trial counts. The corresponding `_fp_trials.csv` files contain individual corrected traces. `tone_summary.png` shows both groups, and `tone_trials.csv` lists each trial's sound ID, playback timestamps, alignment source, inclusion status, and baseline fit. `metadata.json` also includes the tone settings and trial diagnostics.

After **Update infusion comparison**, the export includes `infusion_summary.png`, `infusion_average.csv` (relative time plus each condition's mean ΔF/F₀, SEM, and event count), and `infusion_events.csv` (condition, event, syringe interval, status, fit statistics, plus `fit_t0_rel_s,A1,tau1_s,A2,tau2_s,C` for `Double exp + offset`). Each loaded condition has an `infusion_drug_trials.csv` or `infusion_sham_trials.csv` with `event,relative_time_s,envelope,f0,dff_percent` for its eligible events. The selected sham color's full-sweep trace is in `infusion_sham_envelope.csv` with `time_s,envelope,syringe_high,filter_edge`. The `infusion_analysis` section of `metadata.json` records both H5 paths, sweep names, settings, and event diagnostics.

After **Fit bleaching curve** on **Infusion bleaching**, the export includes `infusion_bleach_trace.csv` (`time_s,relative_to_infusion_s,envelope,predicted_f0,dff_percent,z_score,smoothed_dff_percent,smoothed_z_score,syringe_high,filter_edge`), `infusion_bleach_summary.png`, and `metadata.json["infusion_bleach_analysis"]` with model parameters (`A₁/τ₁/A₂/τ₂/C`, linear `intercept/slope_per_s`, or `mean`), baseline bounds, `fit_rmse`, `fit_r2`, baseline Z-score statistics, and extrapolation warnings.

After **Fit & compare** on **Infusion comparison → Bleaching comparison**, the export adds `infusion_bleach_comparison_drug.csv`, `infusion_bleach_comparison_sham.csv` (when sham is loaded, using the same 10-column schema), `infusion_bleach_comparison_difference.csv` (`comparison_time_s,drug_dff_percent,sham_dff_percent,dff_diff_percent,drug_z_score,sham_z_score,z_diff,smoothed_dff_diff_percent,smoothed_z_diff,filter_edge`), `infusion_bleach_comparison_summary.png`, and `metadata.json["infusion_bleach_comparison"]`.

The CSV's piezo column is interpolated to the output FP times and is missing outside coverage or across substantial gaps. Precise event intervals are retained in JSON even when an event is shorter than one output sample. An `INCOMPLETE.txt` marker remains if an export fails or is cancelled.

### Right-click figure export

Every figure tab (including **Recording overview**, **Reward average + first lick**, **WaveSurfer channels**, **Tone-aligned FP**, **Lick-aligned FP**, **Lick QC**, **Infusion comparison** Epoch and Bleaching sub-tabs, and **Infusion bleaching**) also supports right-click → **Export…** for `Entire Scene`, individual labeled plots, or `ViewBox`es in **Scalable Vector Graphics (SVG)**, **Image File (PNG, TIF, JPG, …)**, **CSV of original plot data**, **HDF5 Export: plot (x,y)**, and **Matplotlib Window** formats (plus **Copy** for SVG and images). The save dialog defaults to `exports/` so source recording folders remain untouched.

## Environment and verification

The existing `rig` environment contains Python 3.10.20, NumPy 1.26.4, h5py 3.16.0, PySide6 6.11.1, pyqtgraph 0.14.0, OpenCV 4.13.0, matplotlib 3.10.9, and pytest 9.0.3. SciPy **1.15.3** was added without upgrading those packages.

If SciPy needs reinstalling, use the rig interpreter with `-m pip install --no-deps -r requirements.txt`. The requirements file lists only this additional package.

From a terminal in this folder, using the rig interpreter:

```text
python -m fp_viewer
python -m pytest -q
python -m fp_viewer.verify MTH171
python -m fp_viewer.visual_check
python -m fp_viewer.reward_check
python -m fp_viewer.lick_qc_check
python -m fp_viewer.infusion_check
python -m fp_viewer.infusion_bleach_check
python -m fp_viewer.infusion_bleach_comparison_check
```

`visual_check` renders normal/compact windows with both original examples under `logs/qa/`, checks video seeking and playback, and produces a sample export. `reward_check` checks ΔF/F₀ and first-lick samples on the two completed November 6 P0 sessions and accepts explicit H5 paths. `infusion_check` verifies the supplied cocaine and saline sweeps, pre-event fits, sham changes, cancellation, and exports. `infusion_bleach_check` verifies double-exponential, linear, and constant-mean baseline prediction on long saline and dual-camera infusion sweeps, cursor/video seeking, renders, and exports. `infusion_bleach_comparison_check` verifies Drug vs. Sham baseline comparison (`exp2_offset`, `linear`, `mean`) on the 1-hour cocaine and saline sweeps, sham caching, difference trace, compact/normal renders, dual-camera seeking, and exports. These checks render offscreen Qt windows. Application errors are recorded in `logs/fp_viewer.log`.

The two supplied examples match as follows despite the H5 filename subject mismatch:

| H5 suffix | TwoCamera session | Duration | Alignment pulses | Syringe events |
|---|---|---:|---:|---:|
| `0001.h5` | `MTH171_FPOnly_2026-11-04T12-04-22` | 417.05445 s | 42 | 0 |
| `0002.h5` | `MTH171_FPOnly_2026-11-04T12-12-13` | 462.37225 s | 47 | 0 |

Project maintenance instructions and the dated modification log are in `AGENTS.md`.
