"""Recast guard-only decisions at their actual stationary pose and time on the primary arm."""

import argparse
from collections import Counter
from contextlib import closing
import json
import math
import os
from pathlib import Path

import numpy as np
from go2_mujoco.design import CURRENT, ROOT
from go2_mujoco.episode import SceneGuards, SimClock, partial_scan, scan_geometry
from go2_mujoco.renderer import RenderProcess
from go2_perception.navigation import primitive
from go2_perception.vln.episode_mock import effective_mock_capability
from go2_perception.vln.motion_profile import Hold
from go2_perception.vln.supervised import check_clearance
from supervised_guards import to_current_base


def checks(geo, pose, action, cap, now):
    try:
        check_clearance(geo, pose, action, cap, age=now - geo["monotonic_s"])
        return "passes"
    except Hold as exc:
        return str(exc)


def recast(room, e, cap):
    state = e["result"]
    if "observed_turn_disc_unavailable_or_obstructed" not in state["reason"]:
        return None
    d = e["decisions"][-1]
    captured = d["capture_guard"]
    case = e["case"]
    if d["prediction"]["source_frame"]["observation_s"] != d["sim_s"]:
        raise ValueError("capture stamp identity changed")
    source = captured["pose"]
    position = [source["x_m"], source["y_m"], source["yaw_rad"]]
    room.place(position)
    clock = SimClock(room)
    seed = case["motion_seed"]
    g = SceneGuards(room, clock, seed, True)
    clock.advance(d["sim_s"] - clock())
    simulated = g.snapshot()
    if simulated["geometry"] != captured["geometry"] or g.detail != d["capture_scan_detail"]:
        raise ValueError("capture-time scan did not regenerate")
    terminal = next((i["result"] for i in reversed(e["events"]) if i["type"] == "result"), None)
    action = primitive(cap, "left", cap["limits"]["turn_rad"], "stationary diagnostic")
    stage = "observation"
    if state["reason"] == "observed_turn_disc_unavailable_or_obstructed":
        if terminal is None or terminal["started_monotonic_s"] is not None:
            return dict(case=case["id"], stage="moving or unavailable", reason=state["reason"])
        ticket = next(
            i["ticket"]
            for i in e["events"]
            if i["type"] == "episode_dispatch" and i["ticket"]["request_id"] == terminal["request_id"]
        )
        if ticket["proposal"]["identity"]["prediction_id"] != d["prediction"]["prediction_id"]:
            raise ValueError("fresh guard ticket mismatch")
        action = ticket["action"]
        clock.advance(terminal["ended_monotonic_s"] - clock())
        stage = "preflight"
    snap = g.snapshot()
    geo = snap["geometry"]
    ideal_points = room.points()
    tick = math.floor((clock() - 0.05 + 1e-8) * 10)
    rng = np.random.default_rng([seed, tick])
    retained = to_current_base(partial_scan(ideal_points, rng), position, position)
    clear, disc, _ = scan_geometry(retained)
    ideal_clear, ideal_disc, _ = scan_geometry(ideal_points)

    def geometry(c, di, t):
        x = {
            **geo,
            "forward_clear_m": round(c, 4),
            "available": c > 0,
            "directions": ["forward"] if c > 0 else [],
            "monotonic_s": t,
        }
        if di is None:
            x.pop("observed_turn_disc", None)
        else:
            x["observed_turn_disc"] = di
        return x

    actual = checks(geo, snap["pose"], action, cap, clock())
    if actual == "passes":
        raise ValueError("archived terminal turn predicate did not reproduce")
    return dict(
        case=case["id"],
        stage=stage,
        stamp=clock(),
        pose=position,
        added_returns=g.detail["added_returns"],
        actual=actual,
        observed_count=geo.get("observed_turn_disc", {}).get("obstacle_returns"),
        no_injection_count=disc["obstacle_returns"] if disc else None,
        ideal_count=ideal_disc["obstacle_returns"] if ideal_disc else None,
        without_added_side_cluster=checks(
            geometry(clear, disc, geo["monotonic_s"]), snap["pose"], action, cap, clock()
        ),
        ideal=checks(geometry(ideal_clear, ideal_disc, clock()), snap["pose"], action, cap, clock()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    spec = json.loads((args.primary / "manifest.json").read_bytes())
    if spec["arm"] != "primary" or spec["source"]["policy"]["commit"] != CURRENT:
        p.error("a completed scored current primary arm is required")
    cap = effective_mock_capability(
        json.loads((ROOT / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())[
            "capability"
        ]
    )
    cap.update(spec["episode_parameters"])
    rows = []
    with closing(
        RenderProcess(
            Path(os.environ["GO2_WORKSPACE"]) / "envs/model/bin/python",
            ROOT / "configs/go2_front_camera_calibration.yaml",
        )
    ) as room:
        for c in spec["cases"]:
            row = recast(room, json.loads((args.primary / c["id"] / "episode.json").read_bytes()), cap)
            if row:
                rows.append(row)
    with args.out.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
    print(dict(Counter(r["stage"] for r in rows)))


if __name__ == "__main__":
    main()
