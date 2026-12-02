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
- `probe_collect.py` runs one scripted collection round with timed parts and beep cues (timetable in Appendix A, Table A2).
- `eval_accuracy.py` scores rounds in 1 s windows, sweeps thresholds and evaluates the frozen relative rule (Appendix B).
- `gate_b_check.py` runs a live three-step side-camera check (camera rows are not counted while the seat reads 0). It is not the source of the Appendix C seat-gating numbers; those come from `seat_gating_recount.py`.
- `latency_from_influx.py` measures robot command round-trip time (Appendix C).
- `seat_gating_recount.py` recounts the 19 Nov seat-gating test at 35° from the raw camera and seat trials, including the slouch frames removed before the spreader card (Appendix C).
- `logged_hours.py` totals logged time and logging days across all timestamped CSV logs under one folder.
- `daily_qa.py` produces the per-day data quality notes.
- `make_figs_v2.py` draws the timeline, per-label and angle-vs-backrest figures.

## results/
- `eval/` metrics, confusion matrices, threshold sweeps, `frozen_threshold.json` and latency results.
- `figures/` timeline and posture-pattern figures with their summary tables.
- `qa/` daily data quality notes (21–24 Nov 2026).
- `side_view/` side-view classifier metrics.
- `tables/` numeric tables behind the report:
  - [`heldout_rounds_table_I.csv`](results/tables/heldout_rounds_table_I.csv): all four held-out rounds (Table I and Table B1), including Rounds 1–2, with the absolute 37.5° contrast.
  - [`mediapipe_fps_misses_table_A1.csv`](results/tables/mediapipe_fps_misses_table_A1.csv): MediaPipe frame rate and landmark misses (Table A1), with MoveNet for comparison.
  - [`session_rates_table_C1.csv`](results/tables/session_rates_table_C1.csv): seat and camera rates per 19 Nov session (Table C1).
  - [`clock_offset_fig_C1.csv`](results/tables/clock_offset_fig_C1.csv): clock offset and drift for session 20261119_210901 and the 10-session totals (Fig. C1, Table C1).

## sample/
Downsampled real data (angle and pressure only, at most 200 rows per file) so the analysis scripts run end to end. See the main `README.md`, section Sample data.

## Flow
1. Record a round with `analysis/probe_collect.py` while `../system/pc_pipeline/influx_bridge.py` logs camera and chair data to InfluxDB.
2. Check the day's data with `analysis/daily_qa.py`.
3. Score rounds and choose or test the threshold with `analysis/eval_accuracy.py`.
4. Draw figures with `analysis/make_figs_v2.py`.

Raw data, photos and video are not included for privacy; see `../docs/data_access.md`.
