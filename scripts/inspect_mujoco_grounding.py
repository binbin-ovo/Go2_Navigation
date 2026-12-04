"""Post-hoc native mark attribution using rendered geometry. No model or episode controller."""

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from go2_perception.vln.kitchen_scene import Kitchen, TARGETS

ROOT = Path(__file__).resolve().parents[1]


def hit(room, pose, view, point):
    """Ray through the archived native mark center in the full uncropped rectified view."""
    if point is None:
        return None
    w, h = view["size_wh"]
    if not (
        view["rectified"]
        and view["distortion_model"] == "pinhole_radtan"
        and view["crop_xywh"] == [0, 0, w, h]
        and view["padding_ltrb"] == [0] * 4
    ):
        raise ValueError("unsupported view for mark attribution")
    room.place(pose)
    camera = room.model.camera("rgb").id
    K = np.asarray(view["K"])
    # Normalized image edges -> integer pixel-center coordinates; MuJoCo camera looks along -z.
    u, v = np.asarray(point) * [w, h] - 0.5
    ray = np.linalg.solve(K, np.array([u, v, 1.0])) * [1.0, -1.0, -1.0]
    direction = room.data.cam_xmat[camera].reshape(3, 3) @ ray
    gid = np.empty(1, np.int32)
    distance = room.mj.mj_ray(
        room.model,
        room.data,
        room.data.cam_xpos[camera],
        direction / np.linalg.norm(direction),
        np.array([1, 1, 0, 0, 0, 0], np.uint8),
        1,
        -1,
        gid,
    )
    geom = room.model.geom(int(gid[0])).name if distance >= 0 else "sky"
    if geom.startswith("dish"):
        label = "dishwasher"
    elif geom.startswith(("fridge", "freezer", "water_dispenser", "disp_tray", "magnet", "memo_line")):
        label = "fridge"
    elif geom.startswith(("stove", "oven", "hob", "burner")):
        label = "stove"
    elif geom.startswith("chair"):
        label = "chair"
    else:
        label = "background"
    return dict(geom=geom, label=label, distance_m=None if distance < 0 else distance)


def terminal_disc(room, episode, noise):
    """Recast the final guard at its logged pose; this single-snapshot check predicts no later actions."""
    from go2_perception.vln.kitchen_episode import SceneGuards

    obs = next(v for v in reversed(episode["events"]) if v["type"] == "episode_observation")
    ident = obs["proposal"]["identity"]
    pose, stamp = ident["pose"], ident["observed_monotonic_s"]
    room.place([pose["x_m"], pose["y_m"], pose["yaw_rad"]])
    counts = []
    for inject in (False, noise):
        guard = SceneGuards(room, lambda: stamp, episode["case"]["motion_seed"], inject)
        disc = guard.snapshot()["geometry"].get("observed_turn_disc")
        counts.append(disc["obstacle_returns"] if disc else None)
    original = ident["geometry"].get("observed_turn_disc")
    recorded = original["obstacle_returns"] if original else None
    if recorded != counts[1]:
        raise ValueError("recast stationary disc disagrees with archive")
    return dict(
        prediction_id=ident["prediction_id"], with_declared_noise=counts[1], without_noise=counts[0]
    )


def analyze(out, room):
    spec = json.loads((out / "manifest.json").read_bytes())
    rows, summary, discs = [], {}, {}
    for case in spec["cases"]:
        folder = out / case["id"]
        e = json.loads((folder / "episode.json").read_bytes())
        if e["result"]["reason"].startswith("no_supported_search_viewpoint"):
            discs[case["id"]] = terminal_disc(room, e, spec["disc_noise"])
        grid = {r["observation_s"]: r["pose"] for r in e["camera_grid"]}
        enrolled = {
            v["prediction_id"]
            for v in e["events"]
            if v["type"] == "episode_autonomous_identification" and v["decision"] == "identify"
        }
        for d in e["decisions"]:
            pred = d["prediction"]
            ctx = json.loads((folder / d["request"] / "snapshot.json").read_bytes())
            if ctx["current_source"] != pred["source_frame"] or ctx["source_cutoff_s"] != d["sim_s"]:
                raise ValueError("pose, prediction or archived source mismatch")
            surface = hit(
                room,
                grid[d["sim_s"]],
                ctx["history"][-1]["rectification"]["view"],
                pred["target_fraction"],
            )
            rows.append(
                dict(
                    episode=case["id"],
                    target=case["target"],
                    prediction=pred["prediction_id"],
                    point=pred["target_fraction"],
                    hit=surface,
                    enrolled=pred["prediction_id"] in enrolled,
                )
            )
    for target in TARGETS:
        marked = [r for r in rows if r["target"] == target and r["hit"]]
        names = Counter(r["hit"]["label"] for r in marked)
        enroll = Counter(r["hit"]["label"] for r in marked if r["enrolled"])
        summary[target] = dict(
            marked=len(marked),
            mark_centers=dict(names),
            enrolled=sum(enroll.values()),
            enrolled_centers=dict(enroll),
        )
    data = dict(
        method="posthoc_center_ray_on_rendered_geometry_v1",
        summary=summary,
        decisions=rows,
        search_terminal_discs=discs,
    )
    (out / "mark_attribution.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if args.run in ("", ".", "..") or Path(args.run).name != args.run:
        parser.error("expected a run name")
    out = Path(os.environ["GO2_WORKSPACE"]) / "runs/mujoco_bench" / args.run
    with closing(Kitchen(ROOT / "configs/go2_front_camera_calibration.yaml")) as room:
        analyze(out, room)


if __name__ == "__main__":
    main()
