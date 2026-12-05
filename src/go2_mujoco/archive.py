"""Recheck the exact native model inputs, outputs, and geometric scores on disk."""

import json
from pathlib import Path
from go2_perception.vln.episodes import file_sha256
from .scene import score

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "configs/go2_front_camera_calibration.yaml"


def verify_archives(out, spec):
    """Recheck the published metric and native evidence without a renderer or model."""
    from go2_perception.vln.bounded_context import select_context, validate_context

    if file_sha256(CALIBRATION) != spec["calibration_sha256"]:
        raise ValueError("scored camera calibration changed")
    for name, expected in spec.get("implementation_sha256", {}).items():
        if file_sha256(ROOT / name) != expected:
            raise ValueError(f"scored implementation changed: {name}")
    decisions = 0
    files = {}

    def bound_file(root, name, expected):
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("evidence file outside episode")
        if path not in files:
            files[path] = file_sha256(path)
        if files[path] != expected:
            raise ValueError(f"archived image changed: {path}")

    for case in spec["cases"]:
        root = out / case["id"]
        e = json.loads((root / "episode.json").read_bytes())
        if e["case"] != case or e["evaluation"] != score(e["final_pose"], case["target"]):
            raise ValueError(f"case or terminal geometry mismatch in {root}")
        mdl = json.loads((root / "model_session.json").read_bytes())
        identity = json.loads((out / mdl["worker"] / "model.json").read_bytes())
        if (identity["checkpoint"], identity["upstream_code"]) != (spec["checkpoint"], spec["upstream"]):
            raise ValueError("model revision mismatch")
        for row in e["decisions"]:
            req = root / row["request"]
            job = json.loads((req / "job.json").read_bytes())
            ctx = json.loads((req / "snapshot.json").read_bytes())
            n = json.loads((req / "native/result.json").read_bytes())
            pred = row["prediction"]
            plan = ctx["bounded_context"]
            grid = [f for f in e["camera_grid"] if f["observation_s"] <= row["sim_s"]]
            validate_context(plan, job)
            if not (
                select_context(grid, row["sim_s"]) == plan
                and job["decision_time_s"] == row["sim_s"]
                and job["instruction"] == e["grant"]["instruction"] == pred["instruction"]
                and job["episode_id"] == case["id"]
                and n["status"] == "decoded"
                and all(job[k] == n[k] for k in ("episode_id", "decision_id", "clock_epoch"))
                and n["native_selected_frame_indices"] == plan["source_indices"]
                and ctx["current_source"] == ctx["history"][-1]["source"] == pred["source_frame"]
                and len(ctx["history"]) == len(job["frames"])
                and pred["backend"] == "lightnav"
                and pred["mock"] is False
                and n["native_output"] == pred["native_output"]
                and n["waypoints"] == pred["waypoints"]
                and n["decoder_stop"] == pred["native_stop"]
            ):
                raise ValueError(f"native decision or causal identity mismatch in {req}")
            for i, (item, frame) in enumerate(zip(ctx["history"], job["frames"])):
                src = item["source"]
                if (
                    src["observation_s"] != frame["observation_s"]
                    or Path(frame["path"]) != req / f"frame_{i:04d}.png"
                ):
                    raise ValueError("frame index or source timestamp mismatch")
                bound_file(root, frame["path"], frame["sha256"])
                bound_file(root, src["raw_path"], src["raw_sha256"])
            image = pred["source_image"]
            expected = req / "native" / f"input_{plan['source_indices'][-1]:04d}.png"
            if root / image["path"] != expected:
                raise ValueError("native image selection mismatch")
            bound_file(root, image["path"], image["file_sha256"])
            decisions += 1
    return dict(episodes=len(spec["cases"]), native_decisions=decisions, checked_file_paths=len(files))
