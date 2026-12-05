# Dishwasher search evaluation, 2026-12-05

Ten counted, filmed autonomous runs of "Go to the dishwasher and stop." on the real Go2 with the dishwasher **out of view at the start**, one click each:

```bash
GO2_SUPERVISED_LIVE=1 "$GO2_WORKSPACE/envs/core/bin/python" app.py supervised --live-exclusive --autonomous --target dishwasher --operator yushan --move-budget 20 --episode-seconds 360 --area-radius-m 3 --alignment-deg 12
```

Runs 7–10 also set `GO2_SEARCH_SIDE=right`. The dishwasher is the steel one between the fridge (left) and white cabinets (right); the stove and a white panel-front cabinet stand further right along the same wall. The operator judged each result by eye. Private run folders are under `$GO2_WORKSPACE/runs/five_move/`; the full table, including the voided run, is `runs/five_move/evaluation_results.csv` (rows `dishwasher-search`).

**Result: 7 successes, 3 failures (70%).** By start: 5 of 5 with the dishwasher about 60° to the left of the first view, 2 of 5 facing away from it. One further run was voided (not filmed).

| Run | Trial | Code | Start | Outcome recorded by the robot | Operator | Moves | What happened |
|---|---|---|---|---|---|---|---|
| 1 | FXOFsd | 52aac36 | ~60° left | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 6 | 1 search turn; 2 long steps (guard-stopped); right turn; short step; head ~0.30 m |
| 2 | 57zfyd | 52aac36 | ~60° left | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 7 | 1 search turn; 4 forward steps, 1 facing turn; head ~0.28 m |
| 3 | UGafPs | 52aac36 | ~60° left | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 7 | 2 search turns (an edge mark was dropped); 4 forward steps; head ~0.28 m |
| 4 | 3AXpHX | 52aac36 | ~60° left | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 7 | 1 search turn; 4 forward steps, 1 facing turn; head ~0.27 m |
| 5 | fnUiN8 | 52aac36 | ~60° left | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 7 | 2 search turns; 4 forward steps, 1 facing turn; head ~0.29 m |
| 6 | dkLzK0 | 52aac36 | facing away, left sweep | MODEL_STOPPED_ARRIVAL_UNVERIFIED | fail | 5 | 4 search turns reached the stove wall first; the white cabinet panel was marked; a trash bin 0.35 m ahead was taken as the target position: false arrival at the bin |
| 7 | NPQzXS | 638ae3f | facing away, right sweep | BLOCKED_OR_NO_USEFUL_ACTION | fail | 2 | second search turn stopped by the turn-disc guard (chair at the edge of the 0.55 m disc) |
| 8 | cAlDz5 | 173cdd2 | facing away, right sweep | SENSOR_OR_CONTROL_FAILURE | fail | 1 | the first search turn completed but the robot slid 0.12 m (limit 0.10 m), which ended the run |
| 9 | S0EjNp | 4c94863 | facing away, right sweep | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 10 | 5 search turns; 3 forward steps, 2 facing turns; head ~0.34 m |
| 10 | 6HQcJp | 4c94863 | facing away, right sweep | MODEL_STOPPED_ARRIVAL_UNVERIFIED | success | 10 | 5 search turns (two drifted past 0.10 m, run continued); 3 forward steps; head ~0.30 m |

`forward_clear_m` excludes the 0.40 m head and 0.10 m margin, so the head stands at clearance + 0.10 m from the obstacle. In the seven successes the final clearance was 0.17–0.24 m (head 0.27–0.34 m).

The code changed during the set: each of the three failures was followed by a fix, so runs 9 and 10 are the only two on the final code from the facing-away start. That is too few to call that start reliable.

## What was built before the recordings

Fourteen unrecorded search tests the same day (trials Dj0YQM to 6e6PAW, not counted) drove these changes, all in the remembered-target approach (`five_move.py`, `navigation.py`):

- Move limit 20, so a full-circle search leaves moves for the approach (`bc057f7`); alignment band run at 12°.
- The remembered target position lies along the marked direction, not the body axis (`0ad2f57`).
- Turn back toward the remembered position instead of searching when it is off to one side (`0e154b6`), and square up to it above 7° before stepping or stopping (`6b8c786`).
- A step refused on clearance before any command is sent leads to a fresh decision, up to twice (`e6f36ce`).
- Arrival when facing the remembered target with no room for another step (`a897731`).
- Goal 0.20 m from the head: no extra reserve, a long step stops 0.25 m short so the last step is a short one, live LiDAR clearance replaces the remembered distance within 1 m (`f6dd84e`).
- Close steps are planned on the smallest clearance read at that pose in the last 4 s (`5521798`): the steel door drops out of the scan for seconds and the reading jumps about 0.17 m farther.

Changes made during the recorded set: a sighting is not remembered when the model's path runs well past the nearest corridor return, and `GO2_SEARCH_SIDE` (`638ae3f`); turning-space margin 0.03 m instead of 0.10 m, at the operator's request (`173cdd2`); a verified-stopped or drifted turn ends the move, not the episode (`4c94863`).

## Remaining weaknesses

- **Wrong-object marks.** The model marked the white panel-front cabinet beside the stove as the dishwasher three times that day (tests Dj0YQM and 2WiUiZ, run 6) and the stove twice (tests FUjZoG and ekgEAm; in ekgEAm the robot walked to it). Autonomous mode enrolls whatever the model marks. A CLIP ViT-B/32 check was tested offline and rejected: it scored that panel as a dishwasher (0.8–0.96) and the real steel dishwasher mostly as a refrigerator. The right sweep avoids the stove wall from this start; it does not solve the problem.
- **Stop distance.** The dispatch check charges LiDAR reading age × speed (up to about 0.15 m at 1.0 m/s), so the approach ends 0.27–0.34 m from the head, not 0.20 m. A half-speed final step exists (`SLOW_STEP_MAX`, off) and has never run on the robot; its 0.05 m stop lead is a first setting, not a measurement.
- **Turning margin against drift.** Right turns drifted up to 0.12 m; the turn-disc margin is now 0.03 m. An object at the edge of the disc can be touched by the head or rear. No contact occurred.
- **Left drift on forward steps** (about 4° per 0.6 m step) is corrected afterwards by facing turns, not prevented.
- **Step response varies:** 0.60 m requests travelled 0.45–0.89 m; requests of 0.15–0.23 m travelled 0.08–0.23 m.
- **Tests.** 22 tests pinned to the old step floors remain marked expected-fail; the pre-send refusal path and the turn-continuation path have no dedicated test beyond one updated assertion.
