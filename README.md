# Spine Buddy

A desk posture monitor for Imperial College module **DESE71003 Sensing and Internet of Things**. Slouch is judged from the side-camera ear–shoulder angle together with seat and backrest pressure, sitting time is counted from the seat sensor, and a desk robot nods or bends to remind the user. Author: Shiyao Dai.

## Repository layout

```text
system/          the working system
  esp32a_seat/     code for the chair board (seat and backrest sensors)
  esp32b_robot/    code for the desk robot board, plus a servo test tool
  pc_pipeline/     laptop program: camera, posture rule, robot commands, data logging, tests
  mosquitto/       example settings for the message broker
experiments/     the scripts and results behind the report (see experiments/README.md)
docs/            what is stored in the database and why raw data is not shared
```

## Behaviour

On every confirmed sit-down the system captures a 30-second upright baseline. It then enters **MONITOR**.

A slouch is seat pressed, backrest free, and relative angle (1-second median minus baseline) at or above **+13.0°** for 5 seconds. After two minutes of slouch the state is **SLOUCH_ALERT**: the robot nods until the user sits upright, then shows a smile.

After 40 minutes of cumulative sitting the state is **SIT_TOO_LONG**: the robot bends and shows a sad face. If the user is still seated for a further 5 minutes the state is **SEVERE**: the robot stays bent and nods until the user stands. Standing returns the robot to upright with a smile.

| State | Meaning | Robot |
| --- | --- | --- |
| MONITOR | Seated, not in an alert | Upright, smile |
| SLOUCH_ALERT | Slouch held for 2 minutes | Nods until upright, then smile |
| SIT_TOO_LONG | Cumulative sitting reached 40 minutes | Bent, sad face |
| SEVERE | Still seated 5 minutes after SIT_TOO_LONG | Stays bent and nods until the user stands |

SEVERE is sent as the MQTT command `shake` for historical reasons. The robot bends forward and nods.

## Setup

Never commit real credentials. Copy the examples and fill them in locally:

```text
system/esp32a_seat/.env.example            ->  .env
system/esp32a_seat/include/secrets.example.h  ->  include/secrets.h
system/esp32b_robot/include/secrets.example.h ->  include/secrets.h
system/pc_pipeline/.env.example            ->  .env
system/pc_pipeline/.env.readonly.example   ->  .env.readonly
```

For the robot servo UI, copy `system/esp32b_robot/tools/.env.example` to `.env` in the same folder.

The `.env` and `secrets.h` files are gitignored.

Flash both boards with PlatformIO from their firmware folders:

```text
cd system/esp32a_seat
pio run -t upload

cd system/esp32b_robot
pio run -t upload
```

The broker refuses anonymous clients. From the repository root, create the local password file. It stays gitignored:

```text
mosquitto_passwd -c system/mosquitto/passwd <user>
```

`mosquitto.conf` names that file `passwd`, which Mosquitto resolves from the working directory. Start the broker from `system/mosquitto`, then start the live pipeline (Python 3.9–3.12; see `system/pc_pipeline/requirements.txt`):

```text
cd system/mosquitto
mosquitto -c mosquitto.conf

cd ../pc_pipeline
python live_pipeline.py --drive-robot
python live_pipeline.py --drive-robot --demo-timers
```

`--demo-timers` shortens the sitting and severe timers for a live demonstration. Defaults remain 40 minutes and 5 minutes.

From the repository root the same command is `python system/pc_pipeline/live_pipeline.py --drive-robot`. Camera rows are written under `data/raw/`.

## Tests

```text
cd system/pc_pipeline
python -m unittest test_fusion_state.py
```

## Where to check each part of the report

The exact values are in the files below; open the file for the part you want to check.

| Part of the report | Open this file |
| --- | --- |
| Why the camera is at the side, not the front | `experiments/results/tables/frontside_angle_delta.csv` |
| Angle rule compared with machine learning (Appendix A, Table A2) | `experiments/results/side_view/model_metrics.json` |
| Camera frame rate and missed keypoints (Appendix A, Table A1) | `experiments/results/tables/mediapipe_fps_misses_table_A1.csv` |
| First chair sensor test (Appendix A, Fig. A5) | `experiments/results/tables/fsr_18nov_table_B2.csv` |
| Effect of the spreader card on false empty-seat readings | `experiments/results/eval/seat_gating_recount.json` |
| The final slouch threshold | `experiments/results/eval/frozen_threshold.json` |
| Threshold tests in the calibration rounds (Appendix B) | `experiments/results/eval/` |
| Results of the four validation rounds (Table I; Appendix B, Table B2) | `experiments/results/tables/heldout_rounds_table_I.csv` and `heldout_rounds_three_condition.csv` |
| Chair readings saved in the validation rounds (Appendix B, Table B1) | `experiments/results/tables/heldout_chair_snapshots.csv` |
| Robot command replies (Appendix C, Table C1) | `experiments/results/eval/latency_live_20261201.json` |
| Hip visibility in the side view (Appendix C, Table C1) | `experiments/results/tables/hip_visibility_210901.csv` |
| Clock difference between laptop and chair board (Appendix C, Fig. C1) | `experiments/results/tables/clock_offset_fig_C1.csv` |
| Seat and camera data rates (Appendix C, Table C2) | `experiments/results/tables/session_rates_table_C1.csv` |
| The live system's states and rules | `system/pc_pipeline/fusion_state.py` |

## Data

This repository includes analysis scripts, numeric summaries, QA notes, and plots. Raw camera frames, posture photographs, videos, and credentials are not included, for privacy and security. The raw time series (every camera angle, seat and backrest reading, and event of each session) is also withheld for privacy: it records one person's posture and sitting times over several days. The numeric tables behind the report are in `experiments/results/` (see `experiments/README.md`).

Place the 12 side-view landmark CSVs in `data/side_view/`. That folder is gitignored. `experiments/collection/posture_train.py` reads it by default.

### Sample data

`experiments/sample/` holds a short, downsampled extract of real recordings (angle and pressure only, at most 200 rows per file, no images or landmarks) so the analysis scripts run end to end:

- `sample/probe/`: one threshold-selection round (22 Nov 2026), ear–shoulder angle and segment events. The seat readings of this round are only in InfluxDB, so the sample scores the angle alone.
- `sample/fig_session/`: the 19 Nov 2026 spreader session, ear–shoulder angle with seat and backrest readings.

Install `experiments/collection/requirements.txt`, then run from the repository root:

```text
python experiments/analysis/eval_accuracy.py --raw experiments/sample/probe --train-days 2026-11-22 --out-dir experiments/sample/out/eval
python experiments/analysis/make_figs_v2.py experiments/sample/fig_session experiments/sample/out/figs
```

Results from the sample differ from the report because the frames are downsampled. `experiments/sample/out/` is gitignored.

## Licence

Code in this repository is under the MIT licence (`LICENSE`).

Third-party: MediaPipe (Apache 2.0).

## Video

Coursework presentation video (3 min, YouTube): https://www.youtube.com/watch?v=OKz0AEvvoC8
