# The dishwasher benchmark with the December 5 Go2 navigation policy

**The current policy reached the rendered dishwasher in 20/20 starts facing it, 13/20 starts with it to the left, and 3/20 starts facing away.** All 60 episodes ran closed loop with the real LightNav checkpoint and the published hardware policy. Even in the earlier 2/20 benchmark, 71 of 82 nonempty dishwasher marks landed on the target. That study used a different policy, scene, actuator response and grant. The fixed-scene policy comparison below separates those changes.

## Primary outcomes

| Initial view | Strict terminal arrival | Approximate arrival at any time | Wrong terminal object | Ever marked correct object | Ever stepped forward | Median final head distance |
|---|---:|---:|---|---:|---:|---:|
| A · Ahead | 20/20 (100%) | 17/20 | 0 | 20/20 | 20/20 | 0.33 m |
| B · About 60° left | 13/20 (65%) | 12/20 | 2 fridges | 18/20 | 18/20 | 0.36 m |
| C · Facing away, right sweep | 3/20 (15%) | 2/20 | 1 fridge, 1 bin | 10/20 | 11/20 | 1.77 m |

Strict arrival requires the head to end within 0.50 m and face the dishwasher. The predeclared approximate measure allows an earlier visit within 0.70 m but also requires the dishwasher to be the closest named footprint. The protruding fridge was 0.003–0.063 m closer at the terminal pose in nine strict successes that missed the approximate test. Conversely, B-13 and C-08 entered the approximate region and later faced the fridge at termination. The two metrics answer different questions. The table preserves their original definitions and all wrong-object terminals.

| Primary diagnostic | A | B | C |
|---|---:|---:|---:|
| Target visible in the initial native view | 20/20 | 0/20 | 0/20 |
| Ever visible on the sampled native-image grid | 20/20 | 19/20 | 10/20 |
| Correctly enrolled and subsequently supported in at least one view | 20/20 | 18/20 | 10/20 |
| Episodes with an enrollment centered on another surface | 0 | 0 | 10 |
| Search turns to first correct mark, median among discoveries | 0 | 1 | 6 |
| Charged SEARCH turns / forward slots | 0 / 90 | 31 / 69 | 77 / 37 |
| Correct mark centers / nonempty marks | 136/136 | 111/112 | 53/66 |
| OPOS-0 on sampled-visible frames | 21/157 | 57/169 | 30/84 |
| Decisions / native STOP outputs | 157 / 45 | 189 / 10 | 170 / 6 |
| Strict arrivals with a native STOP on the final decision | 11 | 0 | 0 |

Measured SEARCH rotation exceeded 2° on 0, 31 and 72 of those charged turns in A, B and C. All 90, 69 and 37 forward slots respectively traveled over 0.02 m. A native STOP, an application termination and a geometric arrival are recorded independently. For example, A-16 reached the dishwasher and ended on a turn refusal. In the primary arm the application reported `MODEL_STOPPED_ARRIVAL_UNVERIFIED` 19, 16 and 8 times in A, B and C. A target-position or clearance decision can produce that outcome. The primary runs used neither the 360 s deadline nor move-budget exhaustion as a terminal reason.

## Where episodes failed

- **Forward starts.** Every episode produced a correct mark, enrolled the appliance and reached it. In A-01, the application retained the target position as feature matches became inconclusive at close range. This experiment directly shows that LightNav can recognize this simulated dishwasher.
- **Sideways starts.** Of seven strict failures, three ended on clearance, two faced the fridge, one stopped short and one satisfied only the approximate measure. In B-01 LightNav found the dishwasher, the proxy moved forward, and then the policy exhausted its supported search choices. Its final head distance was 1.39 m.
- **Facing-away starts.** Eleven of 17 strict failures ended on a turn-clearance refusal, three stopped before approximate arrival, two faced another object and one satisfied only approximate arrival. Ten episodes never saw the dishwasher in a decision frame. Ten enrolled a mark on a different surface at least once. The false enrollments landed on simulated bags or the bin. These descriptions can overlap within an episode.
- **Turn guards.** At the 15 primary terminals with a recorded turn-disc refusal, ten came from the decision snapshot and five from the later pre-dispatch snapshot. Recasting each stationary scan at its own time reproduced the failed guard. Removing just the synthetic side cluster cleared 14 of those checks (three B, eleven C); ideal rays also cleared those 14. The remaining A check stayed obstructed and the proxy was already at strict arrival. This isolates a sensor contribution to individual refusals without scoring unexecuted continuations.
- **Physical scan evidence.** At accepted decision snapshots, returns above the five-return stationary limit occurred in 22/189 simulated B views against 2/54 physical B views, and 12/170 simulated C views against 0/28 physical right-sweep views. The two final-policy physical C runs contributed 0/25. B used the older 0.55 m disc in the physical study; the current simulation uses 0.48 m. The physical provider builds a 0.5 s cloud window. The bench uses a single delayed ray scan, and its side-cluster injection frequency was an experimental assumption. A decision snapshot may differ from the later preflight or moving guard. These counts do not measure contacts or establish a physical false-alarm rate.

The per-case reports contain native images and unmodified outputs, approximate visibility, the hit surface, SIFT/ORB evidence when available, recent anchors, SEARCH/APPROACH dispatches, trajectory and terminal pose, distances, orientation, scan details and refusal reasons. A probability of correct identity is unavailable from this policy. Failure tags describe observed evidence. A wrong mark can coincide with a clearance refusal or limited travel.

The illustrated cases are the first strict success and first strict failure in declaration order. The yellow cross is the native mark. The map and green dishwasher footprint belong to the evaluator.

![First strict success, A-01](media/mujoco_v2/success-A-01.jpg)

![First strict failure, B-01](media/mujoco_v2/failure-B-01.jpg)

## What changed with the hardware policy

The first four start IDs in each orientation ran once per policy with the same ten-move grant. All 12 paired first decisions had byte-identical prepared input histories and native images, identical timestamps and instructions, and identical native outputs, RVQ codes, STOP bits and decoded waypoint chunks. Later views follow the action actually taken by each policy.

| Frozen policy / grant | Ahead | Initially left | Facing away |
|---|---:|---:|---:|
| December 4 · 10 moves | 1/4 | 0/4 | 0/4 |
| December 5 · 10 moves | 4/4 | 2/4 | 0/4 |
| December 5 · 20 moves, same four starts from primary | 4/4 | 2/4 | 1/4 |

Changing only the policy revision gained three forward-start and two sideways-start strict arrivals, with no matched losses. Across those 12 cases, SEARCH turns fell from 54 to 23 and forward moves rose from 15 to 35. The current application reenrolled 20 times and used target-position memory in eight cases. The historical application tracked headings and recorded zero reenrollments and anchored target-position episodes. In all four facing-away pairs the historical code chose left first and the current code chose right. Both were given the same search-side environment setting. The sweep override is one of the changes under comparison. The code contrast measures the December 5 changes together. The small paired sample does not estimate the separate effect of any single commit.

On these same starts, giving the current policy 20 slots added the C-01 arrival. The narrower start jitter, changed room, camera evidence, motion response and sensing make the published V1 rate a historical reference.

## Sensor, motion and appearance comparisons

These rows use the same three starts per orientation with the current 20-slot policy. Each cell shows strict terminal arrivals followed by approximate arrivals at any time.

| Only change from the primary configuration | A · ahead | B · initially left | C · facing away |
|---|---:|---:|---:|
| Matched primary subset | 3/3 · 3/3 | 1/3 · 1/3 | 1/3 · 0/3 |
| Ideal instantaneous LiDAR | 3/3 · 3/3 | 2/3 · 2/3 | 2/3 · 1/3 |
| December 4 motion response | 2/3 · 0/3 | 0/3 · 0/3 | 0/3 · 0/3 |
| Flat materials, identical collision geometry | 3/3 · 3/3 | 1/3 · 1/3 | 1/3 · 1/3 |

Ideal sensing gained one strict arrival each in B and C on matched cases. B-01 still failed under ideal sensing. Clearing one veto therefore cannot be counted as a successful rollout. Returning only to the earlier motion distribution lost one strict arrival per orientation. All nine flat-material cases retained their matched strict outcome, although five of nine first native chunks changed and a C run ended at another object. Appearance affected proposals and paths. Nine pairs in this kitchen provide little evidence about other rendering styles or real kitchens.

Across all 111 scored episodes the evaluator found zero attempted swept-box intersections and zero guard-approved turns within its declared 0.12 m drift-risk envelope. Dedicated tests exercise both a near miss and a rejected intersection. The physical 0.03 m margin still needs independent measurement near obstacles. The synthetic proxy has no legs or native Unitree avoidance response.

## Runtime, validation and next measurement

The six arms completed **111 episodes, 917 real LightNav decisions and 670 charged movement slots**. A read-only audit verified every episode, all native decisions and 8,682 bound file paths. The actual worker time was 1.79 s median, 1.92 s at the 95th percentile and 2.68 s maximum. Each episode used the same 1.75 s virtual stationary decision delay. Episode host time totaled 34.7 minutes, plus six worker loads of 45.2–46.4 s each. Sampled peak MPS allocation was 8.37 GiB, MPS driver memory 9.08 GiB and peak worker RSS 11.03 GiB. These memory measurements overlap on the Mac.

| Verification on the existing environments | Result |
|---|---|
| Full core suite with renderer enabled | 605 passed, 15 skipped, 22 expected failures, 6 non-strict unexpected passes, 0 failed (85.21 s) |
| Focused core simulator and parity tests | 20 passed, 1 model-environment ray-casting skip (1.07 s); included in the full core count |
| Native LightNav and evaluator tests in the model environment | 15 passed, 0 skipped, 0 failed (5.15 s) |
| Original V1 archive check | 80 episodes, 650 native decisions, 6,377 bound file paths |

Of the 15 core skips, 12 require the native LightNav runtime and one requires native MuJoCo ray casting. Those ran in the model suite. The physical Go2 test stayed disabled. The old November 19 THKUcr private regression has its summary but lacks its raw request directory. The 22 expected failures and six unexpected passes reflect pre-existing non-strict marks for historical step-floor expectations. The scored simulation introduced no new expected-failure marks.

For Claude's next physical measurement, repeat a small set of right-sweep facing-away starts at the taped pose on the frozen hardware behavior. Save the camera-bound and pre-dispatch LiDAR snapshots separately for each turn, including acquisition age, observed return counts and nearby object positions. Measure lateral drift and final head distance and heading independently, and preserve the operator judgment and native mark. This directly tests the observed discrepancy in turn refusals and makes strict and approximate arrival calculable on the same real episode. Keep the published guard and motion parameters for that comparison.

A separate policy review could test requiring a second confirming view before trusting a newly enrolled search mark for the first approach. The relevant cases are the physical panel/bin confusion and the simulated rear-bag enrollments. Measure missed correct targets and extra decisions as well as false enrollments before changing the hardware policy.

## Physical comparison

The operator counted 6/10 forward starts on December 4 across changing policy revisions. One successful run reached the target then turned away. On December 5 the operator counted 5/5 from about 60° left on `52aac36` and 2/5 facing away across revisions and sweep directions. The right-sweep subset was 2/4, including 2/2 on the final behavior at `4c94863`. A separate unfilmed run was voided. These denominators and human judgments differ from the frozen geometric criteria. The original simulated 2/20 was for the dishwasher among 80 four-target trials. [December 4 physical record](DISHWASHER_EVALUATION_20261204.md) · [December 5 physical record](DISHWASHER_SEARCH_EVALUATION_20261205.md)

## Frozen design


The primary benchmark runs the December 5 hardware policy at c4cbf7b3a79afbe3cef2b321ef9203c116d40e82. It uses the physical launch settings and archived numerical capability fields. The fixture marks the actuator synthetic. A, B and C each have 20 starts with seed 20261205, 2.35–2.65 m base-to-target range, ±0.13 m lateral offset and ±5° yaw jitter. A faces the dishwasher. B faces 60° to its right and searches left. C faces away and searches right. Start IDs and poses are generated independently of outcomes.

The primary arm uses matched appearance, the observed-motion distribution, delayed partial scans and 20 slots. Afterward, current10 and legacy10 compare four starts per orientation under identical 10-slot grants. The December 4 policy at 680e42c474d54d5507473c6a6c16489e6b386a03 cannot authorize 20. Its code predates configurable sweep direction. The ideal, original and flat arms change only the scan condition, motion distribution or rendered materials respectively, each on the first three starts per orientation. All arms share the same underlying scene, start IDs, instruction, decision-time policy for observations, virtual time, pose jitter and slot-level random seeds.

Strict arrival is terminal, head 0.40 m ahead of the base, within 0.50 m of the correct footprint and facing it first. The approximate measure counts ever reaching within 0.70 m of the nearest named footprint, facing the dishwasher or within 20° of its nearest point with no other named footprint first on the heading ray. It is checked on the 4 Hz pose grid and at termination. Wrong-object arrivals are scored separately. This proxy allows reaching and then turning away, as in the physical operator's scoring. Both criteria are fixed before model runs. The target's distribution over a 112 × 64 ray grid in the native RGB frame, exact mark hit, automatic reference enrollment, confirmed identity, actual movements, guards and per-decision timing are evaluator diagnostics. A hit is geometric overlap of a mark center with a modeled surface. It does not imply verified identity. Missing target memory or probability is recorded as unavailable.

The simulation inputs are the instruction and causal camera history. Evaluator geometry and labels do not enter inference. Raw frames, exact processor inputs, native outputs, guard data and action tickets are private run artifacts. The camera is level, 0.28 m high and 0.335 m in front of the base. Projection uses the measured equidistant calibration, the hardware rectification and the official LightNav processor. Mount extrinsics and object poses are assumptions. Source checkout validation and worker asset verification run before scoring.

The response envelopes interpolate the December 5 observed ranges of 0.45–0.89 m travel on a 0.60 m forward request and 0.08–0.23 m travel over the 0.15–0.23 m short requests. Simulated left yaw drift is uniformly 2–6° per 0.60 m request, lateral drift on a 30° turn is uniform within ±0.12 m right and ±0.07 m left, scaled with turn request. The distributions are assumptions. An alternate arm retains the original December 4 response. Surface-gap checks sample the swept box every ≤1.5 cm and ≤2°. For a guard-approved turn, a gap within 0.12 m plus the angular sampling allowance is flagged as possible contact under uncertainty. A rejected overlapping pose is counted separately. No Unitree avoidance service, physical contact dynamics or leg motion is simulated.

Partial LiDAR uses 10 Hz ray casts, 50–150 ms scan age, reprojection through the acquisition pose, a missing 16° sector, 22% point dropout, intermittent frontal dropout, 4 mm coordinate noise and occasional small side clusters. Ideal scans are instantaneous using the same rays. Unseen sectors and distances beyond 4 m are unobserved. Both feed the checked-out production ground/clearance/swept-disc implementation. Clearance memory samples while the proxy stands still. Each prediction consumes 1.75 virtual seconds at rest in every arm. Measured model latency is recorded separately. The 360-second limit uses simulation time.

All claims refer to one synthetic kitchen. Its procedural steel, plank floor, cabinets, bin, chair and countertop details approximate the measured camera views. No private image is used as a texture. Native reflections, clutter, actual traffic, contact and safety behavior cannot be inferred from this experiment.

### Scored freeze

One technical smoke episode, eight completed preliminary episodes and one interrupted preliminary episode remain in the private directory `dishwasher-20261205-v2`. Source inspection showed that the proxy omitted the physical actuator's post-release observation interval. The complete scored matrix ran under a fresh name after the timing correction. The proxy models the first eligible verification for a stationary body, 3.0 s after release, after its 1.0 s settling period. A verified turn ending beyond its translation budget reports the settled drift termination while retaining any earlier guard reason. Every arm uses these identical actuator semantics. No scene, seed, distribution, threshold or policy was changed in response to preliminary outcomes.

## Source and runtime

The scored collector is `fbf37859b60e11d9b3c68b04a1677b28133f1938`. The current production source is `c4cbf7b3a79afbe3cef2b321ef9203c116d40e82`. Its last commit documents the results on `4c94863`; the navigation and guard files have identical contents at those two revisions. Git lists 25 commits between the historical and current policy pins. The paired historical policy runs from a detached checkout of `680e42c474d54d5507473c6a6c16489e6b386a03`. A read-only integrity pass on the original 80 episodes checked all 650 native decisions and 6,377 bound file paths (manifest SHA-256 prefix 6c5eabcb99a3). The original December 4 publication remains available at `343a2d29d6442fcedfdc5a1b59d7776f26329445`. [Original benchmark](https://github.com/binbin-ovo/Go2_Navigation/blob/343a2d29d6442fcedfdc5a1b59d7776f26329445/docs/MUJOCO_EVALUATION.md)

Each scored arm started with a clean checkout. The harness verified the actual imported module paths against the selected worktree, checked the policy tree against Git, checked inherited executor and UI methods, and recorded SHA-256 for 22 policy/runtime inputs and nine bench inputs. The historical arm loaded its own policy, worker, calibration, guard and model config using the same V2 sensor/actuator adapter. The guard is the numerical implementation from `hardware/supervised_guards.py`. The simulator never opens a transport or a robot command client. For the standing-clearance window the bench invokes the unchanged production reader at 20 Hz during the 1.75 s stationary inference interval and uses the virtual monotonic clock. Synthetic exposure has a known timestamp; real transport delay and clock uncertainty vary. Full paths, hashes, both checkout IDs, grant values, imported constants, physical motion limits, scene XML identity and asset manifest identities are in each arm's `manifest.json`. [Parity check](../src/go2_mujoco/design.py) · [Numerical capability fields](../configs/mujoco_episode_parameters.json)

| Current production file | SHA-256 prefix |
|---|---|
| navigation.py | `4872bfd24a9d` |
| vln/five_move.py | `548f3d652517` |
| vln/episode_app.py | `5866406a6b3b` |
| vln/episode_grounding.py | `ec3857b79a70` |
| vln/motion_profile.py | `1c18fbe12875` |
| hardware/supervised_guards.py | `767b406fce3e` |
| scripts/vln_shadow_worker.py | `58e7efd25ded` |
| scripts/lightnav_worker.py | `091e1a488572` |

The effective forward floor is 0.15 m and the turn floor is 12°. Native caps are 0.60 m and 30°. Forward stopping lead/reserve are 0.10/0.25 m, right turn 4°/8°, left turn 10°/12°. The current disc has 0.45 m body reach plus the 0.03 m margin. The 0.50 m bound on the unknown model origin, the 0.02941 rad effective yaw mapping and the 0.05236 rad yaw uncertainty come from the recorded capability. These are distinct from the virtual camera mount. The previous policy derives its own 0.55 m disc from its source. Both use the same physical command rates and the declared episode configuration. Current target memory, reenrollment, heading tracking, stop overrides and final-step logic run in their original production modules.

The 36 GiB Apple M3 Pro on macOS 26.6.2 ran the core policy under Python 3.12.11, OpenCV 4.11.0 and NumPy 1.26.4. The renderer and worker used Python 3.11.13, MuJoCo 3.3.7, OpenCV 5.0.0, NumPy 2.4.6, Torch 2.10.0 and Transformers 5.8.0. LightNav-0 ran BF16/SDPA on MPS with cached preprocessing and the official `VLNQwen3VLProcessor`. Checkpoint, processor and RVQ revision `826dc5fbfa37afa8293d2e336d329b6ffc0bfb64`, upstream code `3015508b70fb6e30bbd66701e94c9b916dcb8df8`, runtime patch SHA-256 `bec34b7d855f33ac94ec212a61ca507d2d677d82441add0cd1b2dfe7088e554c`. The worker recomputed hashes of the cached source and checkpoint files at startup. The checkpoint shard hash begins `ffc4a925378a`, the processor config `ac89ec99ea77` and the action-tokenizer manifest `00d77ae028ed`. Each case records the identity and memory measurements of its actual worker.

## What the cameras saw

I compared the saved 448 × 256 native model inputs from the first decision in physical trials EjHZfq (A), FXOFsd (B) and 6HQcJp (C) with their simulated counterparts. Both chains start with 1280 × 720 equidistant RGB, rectify with the same calibration to a 1280 × 720 pinhole image, then resize the full view for the official processor. The rectified focal lengths are 769.78 and 771.93 pixels. The edge-to-edge pinhole field of view is approximately 79.5° horizontally and 50.0° vertically. The simulation first renders a wider perspective image to synthesize the raw fisheye pixels. There is no extra fisheye correction on an already rectified native image.

In the initial A frame the physical dishwasher spans roughly 17% of image width and 42% of height by visual inspection. The corresponding simulated surface spans about 17% by 44% by mesh projection. Both B and C first views show the kitchen without the requested dishwasher. The physical B has a rounded bin, a bright window and a chair that partially occludes the stove area. The simulated bin is rectangular and shifts position in the image. Physical steel reflects the room and light, and cabinet and floor textures change with viewpoint. Static color bands and simplified geometry reproduce fewer of these details. The white panel, stove, rear clutter and chair are also approximations. Exact paired images, timestamps and hashes are local under `physical-frame-reference/`. No physically measured camera-to-base transform or measured 3D kitchen reconstruction is available.

## Reproduction

The actual Mac run used `RUN=dishwasher-matched-20261205`, the feature worktree at the collection revision, and the legacy checkout at `$GO2_WORKSPACE/code/worktrees/codex-mujoco-policy-680e42c`. Its complete table is `$GO2_WORKSPACE/runs/mujoco_parity/dishwasher-matched-20261205/summary/comparison.md`. In the following commands, `REPORT` is the published feature checkout. Use fresh names for both detached worktrees and output directories. The two environments and cached model must already exist under the robotics workspace.

```sh
export GO2_WORKSPACE=/Users/yushan/Robotics/Go2
export GO2_HARDWARE=0 GO2_SUPERVISED_LIVE=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=cgl OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
REPORT="$GO2_WORKSPACE/code/worktrees/codex-mujoco-hardware-parity"
FROZEN="$GO2_WORKSPACE/code/worktrees/mujoco-v2-reproduction"
OLD="$GO2_WORKSPACE/code/worktrees/mujoco-v2-dec4-reproduction"
REV=fbf37859b60e11d9b3c68b04a1677b28133f1938
git -C "$REPORT" worktree add --detach "$FROZEN" "$REV"
git -C "$REPORT" worktree add --detach "$OLD" 680e42c474d54d5507473c6a6c16489e6b386a03
CORE="$GO2_WORKSPACE/envs/core/bin/python"
MODEL="$GO2_WORKSPACE/envs/model/bin/python"
cd "$FROZEN"
RUN=dishwasher-v2-reproduction-01
OUT="$GO2_WORKSPACE/runs/mujoco_parity/$RUN"
for arm in primary current10 legacy10 ideal original flat; do
  "$CORE" scripts/run_mujoco_parity.py --run "$RUN" --arm "$arm" \
    --legacy-root "$OLD" --bench-commit "$REV" || exit 1
done
cd "$REPORT"
export PYTHONPATH="$REPORT/src:$REPORT/hardware:$REPORT/scripts"
"$MODEL" scripts/review_mujoco_parity.py "$OUT" --dest "$OUT/review"
"$CORE" scripts/summarize_mujoco_parity.py "$OUT" "$OUT/review" --dest "$OUT/summary"
"$CORE" scripts/inspect_mujoco_turn_refusals.py "$OUT/primary" --out "$OUT/turn-refusals.json"
"$CORE" scripts/compare_mujoco_guard_evidence.py "$OUT/primary" --physical-root "$GO2_WORKSPACE/runs/five_move" --out "$OUT/guard-comparison.json"
"$CORE" scripts/compare_mujoco_camera_inputs.py --physical-root "$GO2_WORKSPACE/runs/five_move" \
  --primary-arm "$OUT/primary" --private-dest "$OUT/physical-frame-reference"
```

`--resume` accepts the same arm with an identical manifest, skips sealed episodes and preserves interrupted directories under new names. The last two commands read the recorded December 5 guard events and three local native-image references respectively. Collection, scoring and the synthetic panels run independently of those recordings. Each episode contains `episode.json`, the 4 Hz poses, archived raw/rectified frames, bound jobs, exact native images and decoder results. Per-case JSON and HTML in `review/<arm>/` show all decisions, including failures. `summary/comparison.json` includes all denominators and matched-case outcomes.

The archive checker verifies frame hashes, causal context, model outputs, input identity and terminal scoring. `inspect_mujoco_turn_refusals.py` reconstructs the last stationary scan or the later pre-dispatch scan at its own timestamp. Its ideal and no-added-cluster checks evaluate the same frozen pose. It cannot establish what would have happened after an alternative decision.

Run the checks from the published feature checkout using the environment variables defined above.

```sh
cd "$REPORT"
GO2_MUJOCO_TEST=1 LIGHTNAV_ASSETS= "$CORE" -m pytest -q -p no:cacheprovider --disable-warnings
GO2_MUJOCO_TEST=1 LIGHTNAV_ASSETS= "$CORE" -m pytest -q -p no:cacheprovider \
  tests/test_mujoco_parity.py tests/test_mujoco_parity_review.py
LIGHTNAV_ASSETS="$GO2_WORKSPACE/weights/lightnav" "$MODEL" -m pytest -q -p no:cacheprovider \
  tests/test_bounded_native_integration.py tests/test_lightnav_runtime_integration.py tests/test_mujoco_parity_review.py
```

The recorded run also supplied pytest's XML output option for `pytest-core.xml`, `pytest-parity.xml` and `pytest-model.xml` in the scored run directory. The original December 4 archive was checked with its `verify_archives` function in a read-only invocation.
