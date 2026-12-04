# Dishwasher evaluation, 2026-12-04

Ten counted autonomous runs of "Go to the dishwasher and stop." on the real Go2, one click each (`app.py supervised --live-exclusive --autonomous --target dishwasher --move-budget 10 --episode-seconds 360 --area-radius-m 3 --alignment-deg 15`). Start: a taped mark about 2.5 m from the dishwasher, facing it, fridge immediately to its left. The operator judged each result by eye. Private run folders are under `$GO2_WORKSPACE/runs/five_move/`; the full table, including voided runs, is `runs/five_move/evaluation_results.csv`.

**Result: 6 successes, 4 failures (60%).** Seven further runs were voided: system faults later fixed (3), the robot moved externally at start, low disk space, one not filmed, and one operator rerun.

| Run | Trial | Code | Outcome recorded by the robot | Operator | What happened |
|---|---|---|---|---|---|
| 1 | EjHZfq | 974ad9d | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 2 forward steps; stop 0.43 m clear |
| 2 | XMR9C4 | 974ad9d | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | search left, re-find right, 2 steps; stop 0.59 m clear |
| 3 | 2busw8 | 0288fda | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 1 step, right turn, 1 step; stop 0.56 m clear |
| 4 | aplYl6 | a8bb5de | SENSOR_OR_CONTROL_FAILURE | success | reached it (head ~0.47 m), then searched away |
| 5 | M4zt7f | 8aca2f9 | BLOCKED_OR_NO_USEFUL_ACTION | fail | early model STOP; empty native path refused the next step |
| 6 | SpImix | 91bf224 | BLOCKED_OR_NO_USEFUL_ACTION | fail | model only turned in place; no forward step allowed |
| 7 | vzYIom | 9492f8c | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 2 straight steps; stop 0.37 m clear |
| 8 | CldzO1 | 9492f8c | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | full sequence: override, 0.20 m final step, head ~0.40 m |
| 9 | NbokbR | 9492f8c | SENSOR_OR_CONTROL_FAILURE | fail | alignment turn refused by 3-4 flickering LiDAR returns |
| 10 | QWDVEI | 680e42c | MOVE_BUDGET_EXHAUSTED | fail | first mark unconfirmed; 10 left search turns, never re-found |

`forward_clear_m` excludes the 0.40 m head and 0.10 m margin, so the head stands at clearance + 0.10 m from the obstacle.

## Code changes made during the evaluation

Each run used the commit in its row. In order: 5 s post-release stillness window; arrival clearance 0.55 m; LiDAR smear tolerance in the turn disc (20 mid-turn, 5 before a turn); 0.20 m final approach step with 0.20 m reserve and arrival at 0.40 m clearance; heading tracking 12 deg and 4 views; arrival when the target leaves the view after a forward step at stopping distance; approach step when the overridden model STOP leaves an empty path or the model only turns in place toward an aligned target. Details are in `AGENT_HANDOFF.md`.

## Remaining weaknesses

- **Search without a confirmed target spins one way** (run 10). `target_heading` exists only after a feature-verified sighting; an unconfirmed but centred first mark gives the search nothing to steer by.
- **Close-range identity.** The fisheye makes the target look reached early, and the plain front gives too few ORB/SIFT matches; the run relies on heading tracking for the last metre.
- **Lateral drift.** Straight steps drift 4-5 deg; with a ±15 deg band and a 20 deg minimum turn, small offsets are never corrected (an earlier run ended at the fridge).
- **Step length is nonlinear**: 0.15 m requested travels 0.11 m; 0.30 m travels ~0.43 m; 0.60 m travels 0.70-0.88 m.
