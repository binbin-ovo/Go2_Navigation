"""Frozen matrix, score definitions and source-identity checks for the dishwasher comparison."""

import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .scene import kitchen_xml, score

CURRENT = "c4cbf7b3a79afbe3cef2b321ef9203c116d40e82"
LEGACY = "680e42c474d54d5507473c6a6c16489e6b386a03"
CHECKPOINT = "826dc5fbfa37afa8293d2e336d329b6ffc0bfb64"
UPSTREAM = "3015508b70fb6e30bbd66701e94c9b916dcb8df8"
PATCH = "bec34b7d855f33ac94ec212a61ca507d2d677d82441add0cd1b2dfe7088e554c"
ROOT = Path(__file__).resolve().parents[2]
ARMS = {"primary": 20, "current10": 4, "legacy10": 4, "ideal": 3, "original": 3, "flat": 3}
MODULES = [
    "go2_perception.navigation",
    *[
        "go2_perception.vln." + n
        for n in (
            "five_move",
            "episode_app",
            "episode_grounding",
            "bound_proposal",
            "motion_profile",
            "supervised",
            "supervised_executor",
            "bounded_context",
            "model_preprocessing",
            "calibration",
            "shadow_worker",
            "interactive_app",
            "pretrained",
            "episode_mock",
        )
    ],
    "supervised_guards",
]


def matrix(arm, seed=20261205, smoke=False):
    rows = []
    for i in range(1 if smoke else ARMS[arm]):
        for j, (condition, offset, side) in enumerate(
            (("A", 0, "left"), ("B", -60, "left"), ("C", 180, "right"))
        ):
            rng = np.random.default_rng([seed, i, j])
            distance, lateral, jitter = (
                rng.uniform(2.35, 2.65),
                rng.uniform(-0.13, 0.13),
                rng.uniform(-5, 5),
            )
            along = math.sqrt(distance**2 - lateral**2)
            yaw = math.atan2(-lateral, along) + math.radians(offset + jitter)
            rows.append(
                dict(
                    id=f"{condition}-{i + 1:02}",
                    condition=condition,
                    target="dishwasher",
                    range_m=distance,
                    pose=[2 - along, lateral, math.atan2(math.sin(yaw), math.cos(yaw))],
                    motion_seed=int(rng.integers(2**32)),
                    search_side=side,
                    max_moves=10 if arm in ("current10", "legacy10") else 20,
                    lidar="ideal" if arm == "ideal" else "partial",
                    motion="original" if arm == "original" else "observed",
                    appearance="flat" if arm == "flat" else "matched",
                )
            )
    return rows[:1] if smoke else rows


def arrival(pose, target):
    """Approximate arrival: within 0.70 m, closest semantic footprint and facing within 20 degrees.

    Nearest-footprint and heading gates avoid attributing a neighboring appliance to the target.
    The angular test uses the rectangle's closest point; strict arrivals also satisfy facing.
    """
    from .scene import HEAD_M, OBJECTS

    strict = score(pose, target)
    x, y, yaw = pose
    hx, hy = x + HEAD_M * math.cos(yaw), y + HEAD_M * math.sin(yaw)
    fx, cy, w, d, _ = OBJECTS[target]
    dx = float(np.clip(hx, fx, fx + d)) - hx
    dy = float(np.clip(hy, cy - w / 2, cy + w / 2)) - hy
    error = abs(math.remainder(math.atan2(dy, dx) - yaw, 2 * math.pi))
    nearest = min(strict["objects"], key=lambda k: strict["objects"][k]["distance_m"])
    visible_heading = strict["facing"] == target or error <= math.radians(20)
    approx = (
        strict["distance_m"] <= 0.70
        and nearest == target
        and visible_heading
        and strict["facing"] in (target, None)
    )
    return approx, math.degrees(error)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def parity(policy, commit, bench_commit):
    from go2_perception import navigation
    from go2_perception.vln import five_move, motion_profile
    from .episode import KitchenExecutor, SimulationUI
    from go2_perception.vln.episode_app import EpisodeUI

    policy = policy.resolve()
    if commit not in (CURRENT, LEGACY):
        raise ValueError("undeclared policy revision")
    result = {}
    for key, root, ref in (("policy", policy, commit), ("bench", ROOT, bench_commit)):
        head = git(root, "rev-parse", "HEAD").decode().strip()
        status = git(root, "status", "--porcelain", "--untracked-files=all").decode()
        if status or (key == "bench" or commit == LEGACY) and head != ref:
            raise ValueError(f"dirty tree or revision mismatch: {key} {head} {status}")
        git(root, "merge-base", "--is-ancestor", ref, head)
        result[key] = {
            "commit": ref,
            "checkout_head": head,
            "checkout": str(root),
            "dirty": False,
            "sha256": {},
        }

    def check(key, root, ref, path):
        local = sha((root / path).read_bytes())
        if sha(git(root, "show", ref + ":" + path.as_posix())) != local:
            raise ValueError(f"source identity mismatch: {path}")
        result[key]["sha256"][path.as_posix()] = local

    git(policy, "diff", "--exit-code", commit, "HEAD", "--", "src/go2_perception", "hardware")
    for name in MODULES:
        rel = Path(
            "hardware/supervised_guards.py"
            if name == "supervised_guards"
            else "src/" + name.replace(".", "/") + ".py"
        )
        mod = importlib.import_module(name)
        if Path(mod.__file__).resolve() != policy / rel:
            raise ValueError(f"wrong imported {name}: {mod.__file__}")
        check("policy", policy, commit, rel)
    for rel in (
        "scripts/vln_shadow_worker.py",
        "scripts/lightnav_worker.py",
        "configs/pretrained_vln.yaml",
        "configs/go2_front_camera_calibration.yaml",
        "examples/supervised_navigation/synthetic_cycle.json",
        "requirements-pretrained-vln-macos-tested.txt",
    ):
        check("policy", policy, commit, Path(rel))
    if (
        five_move.select_action is not navigation.select_action
        or any(
            getattr(KitchenExecutor, k) is not getattr(five_move.EpisodeExecutor, k)
            for k in ("arm", "observe", "track", "dispatch", "finish", "tick")
        )
        or any(
            getattr(SimulationUI, k) is not getattr(EpisodeUI, k)
            for k in ("submit_prediction", "auto_identify")
        )
    ):
        raise ValueError("episode no longer uses the production policy")
    for path in [
        *sorted((ROOT / "src/go2_mujoco").glob("*.py")),
        ROOT / "scripts/run_mujoco_parity.py",
        ROOT / "scripts/review_mujoco_parity.py",
        ROOT / "configs/mujoco_episode_parameters.json",
    ]:
        check("bench", ROOT, bench_commit, path.relative_to(ROOT))
    result["effective_constants"] = {
        mod.__name__: {
            k: v
            for k, v in vars(mod).items()
            if k.isupper() and isinstance(v, (int, float, str, dict, list, tuple))
        }
        for mod in (navigation, five_move, motion_profile)
    }
    if commit == CURRENT and (
        navigation.MAX_MOVES != 20
        or five_move.SLOW_STEP_MAX != 0
        or motion_profile.TURN_REACH_MARGIN_M != 0.03
        or motion_profile.RATES != {"forward_mps": 1.0, "turn_radps": 2.0}
    ):
        raise ValueError("requested physical configuration differs")
    return result


def model_identity(identity):
    if (
        (
            identity["checkpoint"],
            identity["upstream_code"],
            identity["processor"],
            identity["patch_sha256"],
        )
        != (CHECKPOINT, UPSTREAM, "VLNQwen3VLProcessor", PATCH)
        or identity["physical_execution_authorized"]
        or identity["runtime"]["device"] != "mps"
        or identity["action_feedback"]
    ):
        raise ValueError("incorrect model, processor, upstream or runtime")
