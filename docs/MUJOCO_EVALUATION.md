# LightNav object navigation in a simulated kitchen

This bench measures whether the real LightNav-0 checkpoint and bounded SEARCH/APPROACH application end up facing the requested object. Each decision sees RGB generated after the previous simulated motion. The bench runs entirely on the Mac.

## Results from December 4

All 80 declared episodes ran at implementation `1ea6626`. There were **10 geometric arrivals (12.5%)**, zero wrong-object arrivals and two additional terminals within 0.50 m that failed the facing test. The model made 650 decisions and the application dispatched 480 kinematic moves.

| Target | Geometric arrivals | Wrong-object arrivals | Median final head distance | SEARCH moves / all moves | Mark centers on target / nonempty marks |
|---|---:|---:|---:|---:|---:|
| Dishwasher | 2/20 (10%) | 0 | 1.23 m | 97/133 | 71/82 |
| Fridge | 0/20 (0%) | 0 | 1.79 m | 102/136 | 64/64 |
| Stove | 3/20 (15%) | 0 | 1.44 m | 68/101 | 66/67 |
| Chair | 5/20 (25%) | 0 | 1.54 m | 62/110 | 34/81 |
| **All** | **10/80 (12.5%)** | **0** | **1.58 m** | **329/480** | **235/294** |

**SEARCH consumed 329 of the 480 move slots used.** Thirty episodes ended at the ten-move limit. Across all episodes, 39 contained at least four consecutive SEARCH turns in the same direction, including five runs with ten. The model emitted OPOS-0 on 356/650 decisions. For the fridge it marked the right mesh on every nonempty mark, yet produced no mark on 114/178 views. Across targets the positive-reference matcher reported `too_few_mutual_matches` on 332 decisions, including 98 dishwasher decisions. Heading tracking supported 77 views. These counters can overlap within the same decision.

**Geometry and policy stopping gave different answers.** Of the ten geometric successes, four ended with an accepted native STOP, five when the target left view at stopping distance, and one when the inspected-area check ended the episode. Of 25 decoded STOPs, the controller overrode nine and accepted 14 as the terminal reason. On the other two decisions the preceding target-loss check ended the episode first. Ten of the 14 accepted native STOPs were farther than 0.50 m from the requested object. Eight had at least 0.40 m of measured forward clearance and lacked supported target grounding, so they did not meet the production override condition. The controller selected the final 0.20 m approach step four times.

**Of the 70 geometric failures**, 30 exhausted the budget, 18 had no supported search viewpoint, 10 ended on a native STOP, four hit the inspected-area limit, three ended on target loss at stopping distance, three were refused on a particular turn disc, and two lacked a native path supporting forward approach. At all 18 no-viewpoint terminals, recasting the final stationary disc at the archived pose produced zero obstacle returns with noise disabled. The declared noise produced six returns in seven cases and seven returns in eleven cases, all above the five-return stationary limit. This isolates the immediate veto on those snapshots. A noise-free closed-loop success rate would need another experiment. This series had two dishwasher marks centered on the fridge, but zero final wrong-fridge arrivals.

Two examples in the private archive illustrate the success definitions. `dishwasher-10/episode.json` ends on a native STOP at 0.358 m. `stove-07/episode.json` ends on target loss at 0.353 m. Both face the correct object. `dishwasher-01/episode.json` has a first mark on the dishwasher, then ends at its move budget 1.153 m away. Centered, collision-free reference paths to each named footprint were checked independently of learned navigation.

The run took **22 min 14 s** from manifest creation to the last episode file, including 44.6 s of worker loading. Worker inference took 1.734 s median, 1.773 s p95 and 2.577 s maximum. Summed worker time was 1,099.8 s, summed episode wall time was 1,282.9 s and simulated time totaled 832.7 s. The worker's peak process-lifetime RSS was 11.05 GiB. Maximum sampled MPS allocation was 8.37 GiB and sampled MPS driver allocation was 9.08 GiB. These measurements overlap on unified memory. The archive check covered 6,377 referenced file paths, 650 native decisions and all terminal scores.

All trials share one kitchen, one camera placement and the same kinematic response model. This study can reproduce repeated search, feature loss, premature stopping and individual wrong marks. It supplies no physical success estimate or independent locomotion validation. Rule activation counts are descriptive. Controller ablations were deferred.

## Reproduction

Use the shared, existing environments from the migrated workspace. This command creates a fresh private directory and refuses to overwrite an existing run.

```sh
export GO2_WORKSPACE=/Users/yushan/Robotics/Go2
cd "$GO2_WORKSPACE/code/worktrees/codex-mujoco-bench"
export GO2_HARDWARE=0 GO2_SUPERVISED_LIVE=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false MUJOCO_GL=cgl OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/hardware"
"$GO2_WORKSPACE/envs/core/bin/python" scripts/evaluate_mujoco_kitchen.py \
  --run kitchen-reproduction-01 --seed 20261204 --per-target 20 --disc-noise
```

Supply the same flags plus `--resume` after an interrupted run. A mismatched manifest is rejected. Completed trial directories are retained. Incomplete directories are renamed and retained before the corresponding trial starts again. To recalculate the CSV and Markdown from completed records without rendering or loading the model, use the following command.

```sh
"$GO2_WORKSPACE/envs/core/bin/python" scripts/evaluate_mujoco_kitchen.py \
  --run kitchen-angular-20261204 --report-only --verify-archives
```

The scored implementation is commit `1ea6626c1d12e5d2e66e889fbb3e7b3fb600f7c6`. The manifest binds nine implementation, policy, guard and configuration files by SHA-256.

The source study starts at `hardware/physical-evidence-integration@680e42c474d54d5507473c6a6c16489e6b386a03`. The December 4 hardware trial summary was read at the later documentation commit `6f8a9134a5ce60aa05878abb367ea91edc0d22c2`. Its 6/10 dishwasher result comprised operator judgments across several policy revisions. The simulated geometric rate has a different denominator and success measure. [Physical trial record](https://github.com/binbin-ovo/Go2_Navigation/blob/6f8a9134a5ce60aa05878abb367ea91edc0d22c2/docs/DISHWASHER_EVALUATION_20261204.md)

## Execution environment

The experiment ran on an Apple M3 Pro with 36 GiB unified memory, arm64 macOS 26.6.2, build 25G83. Core used Python 3.12.11, NumPy 1.26.4 and OpenCV 4.11.0. The isolated render/model environment used Python 3.11.13, MuJoCo 3.3.7, NumPy 2.4.6 and OpenCV 5.0.0. The pinned LightNav worker used PyTorch 2.10.0, Transformers 5.8.0, MPS, BF16, SDPA and no quantization. CGL rendered the scene. The existing local checkpoint, processor and RVQ revision is `826dc5fbfa37afa8293d2e336d329b6ffc0bfb64`. The upstream code revision is `3015508b70fb6e30bbd66701e94c9b916dcb8df8` and its local runtime patch SHA-256 is `bec34b7d855f33ac94ec212a61ca507d2d677d82441add0cd1b2dfe7088e554c`. The worker records this identity and its preparation settings in `invocation-*/worker/model.json`.

## What runs at each decision

1. The proxy follows the last accepted step. On a 4 Hz simulated clock the bench stores its actual intermediate and settled poses. It renders the selected poses on demand. Simulated time pauses during inference. Duplicate stationary views share lossless files and keep distinct exposure and receipt times.
2. The renderer produces a wide perspective image, maps it to the raw calibrated equidistant camera, and sends RGB to the core process. Core runs the same `calibrated_view` as the live application. The episode's existing bounded-context selector picks the two anchors and six recent images, with at most eight unique time indices. An official local LightNav worker receives the instruction, selected rectified images and their times. The trial ID is opaque to model generation. Guard geometry and evaluator target positions stay outside the model inputs.
3. The worker verifies the cached revisions, reconstructs history on each decision, and exports the official 448 × 256 inputs, native text, OPOS, STOP and ten absolute ego-frame SE(2) waypoints. The bench binds the response to its submitted job, native indices, image hash and simulated capture-time guard. Real checkpoint provenance is attached to synthetic-scene proposals.
4. `EpisodeUI.submit_prediction` runs native and prepared-image grounding and maintains chained references. On `IDENTIFYING`, `EpisodeUI.auto_identify` attempts the same three ROI sizes around LightNav's own mark as the autonomous website. A textured but incorrect mark can be enrolled. The evaluator never confirms an instance or supplies an arrival review.
5. `EpisodeExecutor.observe` applies the existing STOP checks, geometric proximity, heading tracking and `navigation.select_action`. Its ordinary `dispatch` spends the move and checks preflight and area constraints. Only the synthetic actuator implements kitchen motion. It records measured simulated progress, guard refusals, settling and the synthetic v2 release record. A terminal policy label and a geometric arrival are independent fields.

The renderer is a local pipe child because MuJoCo is installed under Python 3.11 and the application uses Python 3.12. The worker runs in a separate model process. The core regression suite retains its customary dependencies. [Driver](../scripts/evaluate_mujoco_kitchen.py) · [Scene and scoring](../src/go2_perception/vln/kitchen_scene.py) · [Renderer boundary](../src/go2_perception/vln/kitchen_renderer.py) · [Episode adapter](../src/go2_perception/vln/kitchen_episode.py)

## Scene, camera and guards

The kitchen has a tiled floor, oak cabinetry and stationary appliances along the +x wall. Facing it, the fridge is left of the dishwasher and the stove is right. The wooden chair stands free of the cabinetry. A recessed handle and narrow controls interrupt the otherwise plain dishwasher front. The fridge has two handles, a dispenser, panel seams, paper notes and magnets. The stove has a glass oven door, knobs and four raised burners. The chair has separate legs, slats and seat. The renderer uses procedural materials and geometry.

| Object | Width × depth × height (m) | Center of front edge, x/y (m) |
|---|---|---|
| Dishwasher | 0.60 × 0.60 × 0.85 | 2.00 / 0.00 |
| Fridge | 0.84 × 0.72 × 1.82 | 1.90 / 0.76 |
| Stove | 0.72 × 0.64 × 0.90 | 1.98 / −0.72 |
| Chair | 0.46 × 0.47 × 0.89 | 0.95 / −2.20 |

Camera-to-body placement is a simulation assumption grounded in the local Menagerie `unitree_go2/go2.xml` at `feadf76d42f8a2162426f7d226a3b539556b3bf5` (XML SHA-256 `da4d8ac6887cb3e71963739f46233a33e2d4e4f0ddc2314a2be9b5d4193a2584`). The home keyframe places the trunk at 0.27 m. Its upper head cylinder has center (0.285, 0, 0.010) m and radius 0.050 m. The camera sits at the forward tangent x = 0.335 m and world z = 0.280 m. The XML supplies no optical mount or lens pitch. We assume a level, centered, forward-looking lens. The physical calibration retains its unknown `T_base_camera`.

The ideal renderer has a 76° vertical field of view at 1280 × 720. For each raw pixel we invert the measured equidistant K/D with OpenCV, sample its ray in the wide render, and verify that the entire raw sensor fits. Live-style rectification then uses the measured calibration, balance zero and unchanged optical axes. Body +x is forward, +y left, +yaw counterclockwise. Optical +x is right, +y down, +z forward. The settling clock and camera bound are exact only inside this simulator. [Measured intrinsics](../configs/go2_front_camera_calibration.yaml)

The synthetic scan casts rays from 0.30 m above the floor over ±150° in body coordinates, with denser sampling around the forward corridor. Elevations are uniformly spaced by 0.25° from −45° to +8.75°. A straight-wall control at eight base distances between 0.70 and 2.95 m recovered the expected clearance within 0.02 m. At 0.60 m the floor fit can still become unavailable, which vetoes motion. Floor-directed and obstacle-height rays return the nearest solid surface. The production numerical functions `forward_clearance` and `turn_disc` fit the floor and classify those returns. They subtract the 0.40 m head and 0.10 m margin, preserve gaps in observed floor coverage, and inspect the 0.55 m turn disc. With `--disc-noise`, 15% of seeded scan ticks add 3–7 side returns to the disc input. Counts of up to 5 before a turn and 20 in motion pass the existing noise check. These ideal instantaneous rays do not reproduce the hardware accumulation window, vibration, speckle distribution or sensor dropout. The simulated area inspection is granted for the fixed scene. [Guard implementation](../hardware/supervised_guards.py)

## Motion, declaration and scoring

The actuator interpolates between requested/measured translation pairs (0, 0), (0.15, 0.11), (0.30, 0.43) and (0.60, U[0.70, 0.88]) m. One seeded endpoint is drawn per step. Forward travel accumulates a left yaw of U[4°, 5°] across the step. Turns scale by U[26/30, 34/30] in the requested direction. Intermediate magnitudes, probability distributions and drift evolution are modeling assumptions. The controller requests 1.0 m/s and 2.0 rad/s. The bench advances a kinematic footprint with clearance and area checks each interval of at most 0.05 s, a penetration check before accepting the next pose, and an explicit stationary dwell. It cannot measure legged dynamics, traction, real braking or physical stop reliability.

The seed `20261204` fixes 20 starts per target, interleaved across targets. For each trial the base starts 2–3 m from the front-edge center, with lateral displacement in [−0.30, 0.30] m and yaw within ±20° of the line to that point. Each start has an independent motion seed. The grant for the five-move policy uses the hardware study's 10-move limit, 360 simulated seconds, 3 m area radius and ±15° alignment band. Every grant uses “Go to the {target} and stop.” One matrix is declared before inference. The seeded environment and actions are reproducible subject to runtime numerical variation.

At termination the evaluator offsets the base by 0.40 m along its actual heading, measures shortest planar distance from that head point to the named object's footprint, and intersects the forward heading ray with the named rectangles. Success requires distance ≤0.50 m and the requested footprint to be the first hit. Meeting the same rule for another named footprint is a wrong-object arrival. Chair scoring uses its outer footprint including space between the legs. This is a terminal geometric test. Native STOP, policy-inferred proximity, budget exhaustion and human judgment have distinct meanings.

## Evaluating where the model pointed

A separate, post-hoc evaluator can cast the center of each saved model mark into the rendered scene. It uses the actual decision pose, archived rectified K and MuJoCo's optical transform. It intersects the visible meshes, including handles, notes and glass. It also associates each autonomous enrollment event with its original model image. A center landing on another appliance is evidence about that image. The finite OPOS grid and the surrounding enrollment ROI limit how precisely we can infer the object the model intended. This calculation has no path back into the policy.

```sh
"$GO2_WORKSPACE/envs/model/bin/python" scripts/inspect_mujoco_grounding.py --run kitchen-angular-20261204
```

This reads the closed episodes and writes the private `mark_attribution.json` next to the CSV. It also recasts each terminal no-viewpoint disc with and without the specified noise at the same recorded pose and time. It uses only CPU geometry. [Mark evaluator](../scripts/inspect_mujoco_grounding.py)

## Evidence and regression tests

Private output root is `$GO2_WORKSPACE/runs/mujoco_bench/kitchen-angular-20261204/`. The declaration is `manifest.json`. Each `<target>-NN/episode.json` contains the grant, native proposals, image-based evidence, actions, guard events, actual poses, final evaluation and wall/simulated time. For each decision, inspect `views/*_raw.png`, `decision-NN/frame_*.png` and `decision-NN/native/input_*.png` for raw, rectified and actual model input respectively. Each worker invocation retains its own runtime/model identity. Aggregate files are `episodes.csv` and `report.md`. The earlier engineering run under `runs/mujoco_bench/kitchen-20261204-seed20261204/` is retained separately. Its floor-directed beams were spaced by ground-intercept distance. Near a vertical door this overrepresented the wall and caused the production floor fit to reject a known clear corridor. Independent straight-wall checks selected the angular resolution on clearance accuracy before restarting the entire matrix. The 13 completed development episodes contribute zero rows to the scored series.

```sh
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
GO2_MUJOCO_TEST=1 "$GO2_WORKSPACE/envs/core/bin/python" -m pytest -q -p no:cacheprovider tests/test_mujoco_kitchen.py
"$GO2_WORKSPACE/envs/model/bin/python" -m pytest -q -p no:cacheprovider tests/test_mujoco_kitchen.py -k evaluator_only_native_mark
PYTEST_ADDOPTS=-rs "$GO2_WORKSPACE/envs/core/bin/python" -m pytest -q -p no:cacheprovider tests
LIGHTNAV_ASSETS="$GO2_WORKSPACE/weights/lightnav" "$GO2_WORKSPACE/envs/model/bin/python" -m pytest -q -p no:cacheprovider tests/test_bounded_native_integration.py tests/test_lightnav_runtime_integration.py
```


The full core suite passed **612 tests, with 16 skips and zero failures** in 83.40 s and again in 81.20 s on the publication tree. Twelve opt-in LightNav tests passed separately in the model environment in 4.86 s. The focused core command with CGL passed 11 tests and skipped the model-environment ray test, which passed separately. Thus the two environment-dependent kitchen cases both ran. The hardware case was disabled and an older private November 19 box-trial fixture was unavailable. Both hardware opt-ins were zero throughout. The archive verifier independently recomputed the 80 geometric outcomes. The frozen manifest SHA-256 is `6c5eabcb99a3649069d1e03d1bc659ebf07e6a6a0d7cb231f21e7f9c186ee435`.
