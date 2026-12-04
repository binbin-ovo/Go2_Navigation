# Prompt for Codex: test the navigation model in MuJoCo

Copy everything below the line into Codex.

---

## Goal

Build a MuJoCo test bench that runs our real object-navigation stack (LightNav-0 model + the five-move episode policy) in a simulated kitchen, so we can measure success rates and reproduce the failure modes we saw on the physical Go2 without the robot. Deadline pressure: the course project is due Tuesday 2026-12-08, so prefer a working, honest bench over a perfect one.

## Workspace and rules

- Workspace: `/Users/yushan/Robotics/Go2` (`export GO2_WORKSPACE=/Users/yushan/Robotics/Go2`). Read `START_HERE.md` first.
- Code: `code/navigation`, branch `hardware/physical-evidence-integration`, latest commit `680e42c` (pushed). **Do not commit to that checkout or to `main`.** Create your own worktree under `code/worktrees/` on a new branch, for example `codex/mujoco-bench`, from `680e42c`.
- Environments: `envs/core` (app, tests), `envs/model` (LightNav-0 runtime; has `mujoco==3.3.7`), `envs/hw` (robot SDK; not needed). Model weights: `weights/lightnav`.
- No physical robot. Keep `GO2_HARDWARE=0 GO2_SUPERVISED_LIVE=0`. Do not change hardware timing, guard constants or the camera bound in `hardware/supervised_guards.py`.
- Run outputs go under `runs/` (git-ignored, private). Never commit run data.
- Tests: `GO2_HARDWARE=0 PYTHONPATH=src:scripts:hardware envs/core/bin/python -m pytest -q -p no:cacheprovider tests` must stay green (598 passed, 18 skipped at `680e42c`).

## What already exists (reuse it)

- `src/go2_perception/vln/simulation.py`: `CameraRoom`, a MuJoCo camera proxy (kinematic, not quadruped locomotion) with `render`, `execute_prefix`, `execute_waypoint_policy`, `evaluation`. `src/go2_perception/vln/continuous_simulation.py` and `legacy/run_vln_simulation.py` use it. `docs/PHASE6D_NAVIGATION_EXPERIMENTS.md` documents the earlier waypoint suite and its `MUJOCO_GL=cgl` commands.
- `scripts/simulate_object_search.py`: an earlier offline object-search simulation.
- Unitree Go2 MJCF model: `/Users/yushan/Desktop/mujoco_menagerie/unitree_go2/` (`go2.xml`, `scene.xml`, from MuJoCo Menagerie).
- The episode logic to drive: `src/go2_perception/vln/five_move.py` (`EpisodeExecutor.observe`, `dispatch`, `track`, `target_within_reach`, `stop_premature`) and `src/go2_perception/navigation.py` (`select_action`, `approach_step`, `final_step`, `supported_ground`). `EpisodeFakeGuards` shows how synthetic guards plug in. Grounding and auto-identification: `src/go2_perception/vln/episode_grounding.py`, `episode_app.py` (`auto_identify`, `AUTO_ROI_HALF_SIZES`).
- Real-robot reference behaviour: `docs/DISHWASHER_EVALUATION_20261204.md` (10 runs, 60% success) and `docs/AGENT_HANDOFF.md` (every fix and why).

## What we learned on the real robot (the bench should be able to show these)

1. The model stops early: through the fisheye camera the dishwasher looks reached at 0.6-0.9 m. We now accept a model STOP only when LiDAR forward clearance is below 0.40 m, then take a 0.20 m final step.
2. Close up, ORB/SIFT matching of the plain dishwasher front fails (`too_few_mutual_matches`); we rely on heading tracking (12 deg, 4 views). Once the target fills the view the model stops marking it.
3. Search without a feature-confirmed target turns the same way forever (run QWDVEI: 10 left turns, never re-found).
4. Straight steps drift 4-5 deg left; the ±15 deg alignment band plus 20 deg minimum turn cannot correct small offsets (one run ended at the fridge beside the dishwasher).
5. Step response is nonlinear: 0.15 m requested travels 0.11 m, 0.30 m travels ~0.43 m, 0.60 m travels 0.70-0.88 m. Turns of 30 deg land at 26-34 deg.
6. LiDAR turn-disc noise (3-7 stray returns) used to veto turns; now tolerated (5 before, 20 during a turn).

## Tasks

1. **Scene.** A kitchen scene in MuJoCo with distinct targets in a row along a wall (dishwasher, fridge beside it, stove/oven, plus a free-standing chair), realistic sizes and textures (plain dishwasher front; a textured fridge). Camera matching the Go2 front camera: 1280x720, equidistant fisheye, K and D from the measured calibration `configs/go2_front_camera_calibration.yaml` (fx about 831 px). Render a wide pinhole view and apply the fisheye model, or document the approximation. Mount height and pitch: measure from the Menagerie Go2 head; state what you assumed.
2. **Robot motion.** Start kinematic (teleport the camera body per executed step, like `CameraRoom`), but apply the measured response: travel = f(requested) from point 5, plus heading noise and drift from point 4. Optionally a second mode using the Menagerie Go2 with a simple velocity controller if time allows; label which mode each result used.
3. **Sensors.** Render RGB for the model. Synthesize `forward_clear_m` and `observed_turn_disc` from scene geometry (ray casts from the body, same definitions as `hardware/supervised_guards.py`: clearance excludes 0.40 m head + 0.10 m margin, disc radius 0.55 m), with an option to inject the noise in point 6.
4. **Episode loop.** Drive the real `EpisodeExecutor` decision logic and the real LightNav-0 worker (offline, `HF_HUB_OFFLINE=1`, `envs/model` python) with simulated observations and guards. Use autonomous identification (auto-enroll the model's mark) exactly as the live app does. Do not reimplement the policy.
5. **Experiment.** For each target (dishwasher, fridge, stove, chair): at least 20 episodes from randomized starts 2-3 m away, ±20 deg heading, ±0.3 m lateral. Record success (head within 0.5 m of the correct object, facing it), wrong-object arrivals, outcome codes, moves, final distance, wall time. Save per-episode JSON plus a CSV and a short markdown report with a success-rate table and the main failure reasons.
6. **Ablations** (only if time): with and without the LiDAR STOP override; with and without heading tracking; search that turns back toward the initial mark versus the current one-directional search.

## Deliverables

- New branch with the bench code (`scripts/` and `src/go2_perception/vln/`), tests for the scene and sensor synthesis, and `docs/MUJOCO_EVALUATION.md` with the exact commands, environment versions, scene description, simulation-to-real gaps, and results.
- Do not claim the simulator validates quadruped locomotion; state clearly what is kinematic and what is measured from the real robot.
- Report back: branch name, commit, how to rerun, and the success-rate table.
