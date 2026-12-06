# Experiments

Scripts and results behind the report's data collection, threshold choice and held-out tests. The live system itself is in `../system/`.

## Layout

```
experiments/
├── collection/   # camera posture capture and early classifier work
├── analysis/     # scripted rounds, evaluation, latency and figures
├── results/      # outputs used in the report (numbers and plots only)
└── sample/       # small downsampled data for running the scripts
```

## collection/
Side-view posture capture with MediaPipe Pose.
- `side_v2.py` computes the ear–shoulder angle from the side camera.
- `posture_side.py`, `posture_collect_side.py`, `posture_live_side.py`, `posture_logger.py` record and label side-view sessions.
- `posture_train.py`, `posture_train_side.py` train the single-frame classifiers (random forest, kNN) compared in Appendix A.
- `seat_fsr_monitor.py`, `camera_io.py` are small helpers for the chair sensors and camera.

## analysis/
- `probe_collect.py` runs one scripted collection round with timed parts and beep cues (timetable in Appendix A, Table A3).
- `eval_accuracy.py` scores rounds in 1 s windows, sweeps thresholds and evaluates the frozen relative rule (Appendix B).
- `gate_b_check.py` runs a live three-step side-camera check (camera rows are not counted while the seat reads 0). It is not the source of the Appendix C seat-gating numbers; those come from `seat_gating_recount.py`.
- The Appendix C 16-pair result (median 343.5 ms) is `results/eval/latency_live_20261201.json`. It was derived from robot-echo rows in local live CSVs written by `../system/pc_pipeline/live_pipeline.py`. Those raw CSVs are not in this repository, and the derivation script is not included. `latency_from_influx.py` measures a different interval: fusion state change to robot acknowledgement, read from InfluxDB. It is not the source of that 16-pair summary.
- `seat_gating_recount.py` recounts the 19 Nov seat-gating test at 35° from the raw camera and seat trials, including the slouch frames removed before the spreader card (Appendix C).
- `logged_hours.py` totals logged time and logging days across all timestamped CSV logs under one folder.
- `daily_qa.py` produces the per-day data quality notes.
- `make_figs_v2.py` draws the timeline, per-label and angle-vs-backrest figures.
- `heldout_three_condition.py` scores the four held-out rounds with the full live rule: relative angle ≥ 13.0° AND seat pressed AND backrest empty (hysteresis on > 800, off < 500), on the same 1 s windows as Table I. A round is not scored if its chair samples are more than 1 s from any scored frame; gaps are not filled.
- `heldout_chair_snapshots.py` exports the one chair reading saved per segment for the four held-out rounds and checks it against the posture of that segment.

## results/
- `eval/` metrics, confusion matrices, threshold sweeps, `frozen_threshold.json` and latency results.
- `figures/` timeline and posture-pattern figures with their summary tables.
- `qa/` daily data quality notes (21–24 Nov 2026).
- `side_view/` side-view classifier metrics.
- `tables/` numeric tables behind the report:
  - [`heldout_rounds_table_I.csv`](results/tables/heldout_rounds_table_I.csv): all four held-out rounds (Table I and Table B1), including Rounds 1–2, with the absolute 37.5° contrast.
  - [`heldout_rounds_three_condition.csv`](results/tables/heldout_rounds_three_condition.csv): Table I three-condition column (R1–R2). All four held-out rounds, angle-only scores next to the full three-condition rule. R1–R2 (23 Nov) are scored with the full rule from the continuous InfluxDB `seat` measurement (10 Hz, every scored frame within 50 ms of a chair sample), exported to [`data/seat_influx_20261123_1730.csv`](data/seat_influx_20261123_1730.csv) (timestamp, seat_raw, back_raw, rx_ms; 18000 rows). The default alignment is on `timestamp_ms`. Aligning on `rx_ms` instead (`--clock rx_ms`) gives identical R1–R2 accuracy, false-alarm, recall, confusion counts, backrest-empty share and segment results; the max alignment gap changes (R1 50 → 100 ms, R2 50 → 961 ms, both < 1 s) and the R2 seat-pressed share moves from 0.99948 to 0.99965. R3–R4 (24 Nov) keep the angle-only scores only: InfluxDB logging was not running that night, so the only chair readings are one snapshot per segment.
  - [`heldout_chair_snapshots.csv`](results/tables/heldout_chair_snapshots.csv): Table B2. The per-segment seat and backrest snapshot readings for all four held-out rounds, with pressed (> 800), released (< 500) or between, and whether each fits its segment's posture. All 24 segments fit.
  - [`mediapipe_fps_misses_table_A1.csv`](results/tables/mediapipe_fps_misses_table_A1.csv): MediaPipe frame rate and landmark misses (Table A1), with MoveNet for comparison.
  - [`session_rates_table_C1.csv`](results/tables/session_rates_table_C1.csv): seat and camera rates per 19 Nov session (Table C1).
  - [`clock_offset_fig_C1.csv`](results/tables/clock_offset_fig_C1.csv): clock offset and drift for session 20261119_210901 and the 10-session totals (Fig. C1, Table C1).
  - [`fsr_18nov_table_B2.csv`](results/tables/fsr_18nov_table_B2.csv): 18 Nov seat and backrest summaries. The lowest steady pressed backrest reading is 2366. File name kept from an earlier draft; backs Fig. A1 (not Table B2).
  - [`hip_visibility_210901.csv`](results/tables/hip_visibility_210901.csv): hip angle present on 692 of 11097 frames in session 20261119_210901.

## sample/
Downsampled real data (angle and pressure only, at most 200 rows per file) so the analysis scripts run end to end. See the main `README.md`, section Sample data.

## Flow
1. Record a round with `analysis/probe_collect.py` while `../system/pc_pipeline/influx_bridge.py` logs camera and chair data to InfluxDB.
2. Check the day's data with `analysis/daily_qa.py`.
3. Score rounds and choose or test the threshold with `analysis/eval_accuracy.py`.
4. Draw figures with `analysis/make_figs_v2.py`.

Raw data, photos and video are not included for privacy; see `../docs/data_access.md`.
