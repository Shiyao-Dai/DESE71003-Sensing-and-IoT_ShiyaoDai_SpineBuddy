# Experiments

This folder contains the scripts and results used as evidence in the report. It covers three steps: recording posture data, choosing the slouch rule and its threshold, and testing that rule. The code that runs the live system is in `../system/`.

This page describes what each file is. The exact values are inside the files. Some file names still carry table numbers from earlier drafts; the "In the report" column gives the current numbering.

## Folder structure

```text
experiments/
  collection/   scripts used to record posture with the camera, and the early machine-learning tests
  analysis/     scripts that run the test rounds, score them, and make the figures and tables
  data/         chair sensor readings used to score the first two validation rounds
  results/      the outputs the report uses (numbers and plots only)
    eval/         accuracy and threshold results, the final threshold, robot reply times
    figures/      timeline and posture-pattern figures
    qa/           a data-quality note for each collection day, kept as written at the time
    side_view/    results of the machine-learning classifiers
    tables/       one CSV behind each report table or figure
  sample/       a small extract of real data so the scripts can be run
```

## collection/

| File | What it is | In the report |
| --- | --- | --- |
| `side_v2.py` | Calculates the ear–shoulder angle from the side camera. This angle is the camera input to the slouch rule. | Camera method |
| `posture_side.py`, `posture_collect_side.py`, `posture_live_side.py`, `posture_logger.py` | Record side-view sessions and label each posture. | Camera method |
| `posture_train.py`, `posture_train_side.py` | Train the machine-learning classifiers (random forest and kNN) that were compared with the angle rule. | Appendix A, Table A2 |
| `seat_fsr_monitor.py`, `camera_io.py` | Small helper scripts for reading the chair sensors and the camera. | — |

## analysis/

| File | What it is | In the report |
| --- | --- | --- |
| `probe_collect.py` | Runs one scripted test round. The user holds each posture for a fixed time, guided by beeps. | Appendix A, Table A3 |
| `frontside_angle_delta.py` | Compares how much the angle changes when filmed from the front side and from the side. | Choice of camera position |
| `eval_accuracy.py` | Scores the calibration rounds second by second, tries different thresholds, and tests the final rule. | Appendix B |
| `heldout_three_condition.py` | Scores the four validation rounds with the full rule: angle, seat pressed and backrest empty. | Table I |
| `heldout_chair_snapshots.py` | Exports the chair reading saved for each posture in the validation rounds and checks that it fits the posture. | Appendix B, Table B1 |
| `seat_gating_recount.py` | Counts how often the seat sensor wrongly read "empty" while the user was sitting, before and after the spreader card was added. | Chair sensor method |
| `make_figs_v2.py` | Draws the timeline and posture-pattern figures. | Appendix B |
| `daily_qa.py` | Writes the data-quality note for each collection day. | — |
| `logged_hours.py` | Adds up how long, and on how many days, data were logged. | — |
| `gate_b_check.py` | A quick live check of the side camera together with the seat sensor. No report figure comes from it. | — |
| `latency_from_influx.py` | Measures the time from a posture change to the robot's reply, using the database. The robot reply result in the report does not come from this script. | — |

The robot reply result (Appendix C, Table C1) was taken from the live logs written by `../system/pc_pipeline/live_pipeline.py`. Those logs, and the short script used to summarise them, are not in this repository. The summary is saved as `results/eval/latency_live_20261201.json`.

## data/

| File | What it is | In the report |
| --- | --- | --- |
| `seat_influx_20261123_1730.csv` | Seat and backrest readings recorded continuously during Rounds 1–2. They allow these two rounds to be scored with the full rule. | Table I, three-condition column |

## results/tables/

| File | What it is | In the report |
| --- | --- | --- |
| `heldout_rounds_table_I.csv` | Results of each validation round using the angle alone. It also keeps an older comparison column that the report does not use. | Table I; Appendix B, Table B2 and Figs. B5–B6 |
| `heldout_rounds_three_condition.csv` | The same rounds scored with the full rule. Rounds 3–4 only have angle-based results, because chair data were not being logged that evening. | Table I, three-condition column |
| `heldout_chair_snapshots.csv` | The chair reading saved for each posture in the validation rounds, and whether it fits that posture. | Appendix B, Table B1 |
| `mediapipe_fps_misses_table_A1.csv` | Camera frame rate and how often keypoints were missed, for MediaPipe and for MoveNet. | Appendix A, Table A1 |
| `frontside_angle_delta.csv` | How much the angle changed when filmed from the front side. | Choice of camera position |
| `fsr_18nov_table_B2.csv` | Seat and backrest readings from the first chair sensor test. | Appendix A, Fig. A5 |
| `hip_visibility_210901.csv` | How often the side camera could see the hip during one live session. This is why the angle uses only the ear and shoulder. | Appendix C, Table C1 |
| `session_rates_table_C1.csv` | How often seat and camera data arrived in each live session. | Appendix C, Table C2 |
| `clock_offset_fig_C1.csv` | The time difference between the laptop clock and the chair board clock. | Appendix C, Fig. C1 |

## sample/

A shortened extract of real recordings (angle and pressure only) so the analysis scripts can be run. See "Sample data" in the main `README.md`.

## How the files were used, in order

1. Record a test round with `analysis/probe_collect.py`, while `../system/pc_pipeline/influx_bridge.py` saves the camera and chair data to the database.
2. Check the day's data with `analysis/daily_qa.py`.
3. Score the rounds and choose or test the threshold with `analysis/eval_accuracy.py`.
4. Draw the figures with `analysis/make_figs_v2.py`.

Raw data, photos and videos are not included, for privacy. See `../docs/data_access.md`.
