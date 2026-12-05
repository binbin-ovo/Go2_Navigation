"""Re-audit an immutable run and attribute marks and target visibility after navigation ends.

Run with the model environment for MuJoCo ray casting. No model worker, control or DDS is loaded.
The ray grid samples the actual native view, including occlusion, at one ray per 4 x 4 native pixels.
"""

import argparse
from collections import Counter
from contextlib import closing
import csv
import html
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from go2_mujoco.archive import verify_archives
from go2_mujoco.design import (
    ARMS,
    ROOT,
    arrival,
    model_identity,
    CURRENT,
    LEGACY,
    CHECKPOINT,
    UPSTREAM,
    git,
    sha,
    matrix,
)
from go2_mujoco.scene import Kitchen, OBJECTS, score


def load(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def surface(name):
    if name.startswith("dish"):
        return "dishwasher"
    if name.startswith(("fridge", "freezer")):
        return "fridge"
    if name.startswith(("stove", "oven", "hob", "burner")):
        return "stove"
    if name.startswith("panel"):
        return "panel_cabinet"
    if name.startswith("cabinet1"):
        return "cabinet"
    if name.startswith("cabinet2"):
        return "far_cabinet"
    if name.startswith("rear_") and name.split("_")[1] in (
        "seat",
        "leg0",
        "leg1",
        "leg2",
        "leg3",
        "back",
    ):
        return "rear_chair"
    if name.startswith(("bin", "chair", "table")):
        return name.split("_")[0]
    return "background"


def ray_labels(room, view, uv):
    width, height = view["size_wh"]
    if not (
        view["rectified"]
        and view["distortion_model"] == "pinhole_radtan"
        and view["crop_xywh"] == [0, 0, width, height]
        and not any(view["padding_ltrb"])
    ):
        raise ValueError("native image geometry does not match the supported full-frame resize")
    uv = np.asarray(uv)
    pixel = np.column_stack((uv * [width, height] - 0.5, np.ones(len(uv))))
    optical = pixel @ np.linalg.inv(np.asarray(view["K"])).T
    camera = room.model.camera("rgb").id
    world = (optical * [1, -1, -1]) @ room.data.cam_xmat[camera].reshape(3, 3).T
    world /= np.linalg.norm(world, axis=1)[:, None]
    ids = np.full(len(uv), -1, np.int32)
    distances = np.empty(len(uv))
    room.mj.mj_multiRay(
        room.model,
        room.data,
        room.data.cam_xpos[camera],
        world.ravel(),
        np.array([1, 1, 0, 0, 0, 0], np.uint8),
        1,
        -1,
        ids,
        distances,
        len(uv),
        12,
    )
    return ids


class CameraEvidence:
    def __init__(self, room):
        self.room = room
        self.names = [room.model.geom(i).name for i in range(room.model.ngeom)]
        self.target_ids = [i for i, n in enumerate(self.names) if surface(n) == "dishwasher"]
        u, v = np.meshgrid((np.arange(112) + 0.5) / 112, (np.arange(64) + 0.5) / 64)
        self.grid = np.column_stack((u.ravel(), v.ravel()))

    def read(self, pose, view, mark):
        self.room.place(pose)
        coords = self.grid if mark is None else np.vstack((self.grid, mark))
        ids = ray_labels(self.room, view, coords)
        mask = np.isin(ids[: len(self.grid)], self.target_ids)
        n = int(mask.sum())
        bounds = None
        if n:
            pts = self.grid[mask]
            bounds = [*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()]
        name = None if mark is None else self.names[ids[-1]] if ids[-1] >= 0 else "sky"
        return dict(
            target_samples=n,
            grid_samples=len(mask),
            fraction=n / len(mask),
            target_box_uv=bounds,
            marked_geom=name,
            marked_object=surface(name) if name else None,
        )


def families(reason):
    words = set()
    if any(k in reason for k in ("disc", "geometry", "clearance", "obstruct", "blocked_stall")):
        words.add("clearance rejection")
    if "area" in reason:
        words.add("inspected area")
    if "translation_budget" in reason or "drift" in reason:
        words.add("motion drift")
    return words


def analyze_episode(root, room):
    ep = load(root / "episode.json")
    case, state = ep["case"], ep["result"]
    grid = {r["observation_s"]: r["pose"] for r in ep["camera_grid"]}
    actions = state["attempts"]
    by_prediction = {a["prediction_id"]: a for a in actions}
    enrolled = {
        v["prediction_id"]
        for v in ep["events"]
        if v["type"] == "episode_autonomous_identification" and v["decision"] == "identify"
    }
    rows = []
    target = case["target"]
    cached = {}
    for d in ep["decisions"]:
        pred = d["prediction"]
        req = root / d["request"]
        snapshot = load(req / "snapshot.json")
        native = load(req / "native/result.json")
        stamp = d["sim_s"]
        pose = grid[stamp]
        view = snapshot["history"][-1]["rectification"]["view"]
        image = root / pred["source_image"]["path"]
        if cv2.imread(str(image)).shape[:2] != (256, 448):
            raise ValueError("unexpected native evidence dimensions")
        mark = pred["target_fraction"]
        key = (tuple(pose), tuple(mark or []), tuple(np.asarray(view["K"]).ravel()))
        if key not in cached:
            cached[key] = room.read(pose, view, mark)
        visual = cached[key]
        g = d["grounding"] or {}
        anchors = d["anchors"]
        count = d["anchor_views"]
        anchor = (
            None
            if not count or not anchors
            else np.sort(anchors[-count:], axis=0)[len(anchors[-count:]) // 2].tolist()
        )
        row = dict(
            decision=pred["prediction_id"],
            source_s=stamp,
            pose=pose,
            input=str(image.relative_to(root)),
            input_sha256=pred["source_image"]["file_sha256"],
            mark_uv=mark,
            **visual,
            source_size=view["size_wh"],
            native_size=[448, 256],
            native_stop=pred["native_stop"],
            opos_zero=pred["opos_not_visible"],
            native_output=native["native_output"],
            enrolled=pred["prediction_id"] in enrolled,
            evidence=g.get("method"),
            evidence_status=g.get("status"),
            evidence_detail={
                k: g[k]
                for k in (
                    "inliers",
                    "inlier_fraction",
                    "feature_spread",
                    "median_residual_px",
                    "positive_reference",
                    "tracking",
                )
                if k in g
            },
            remembered_xy_m=anchor,
            anchor_history=anchors,
            identity_confidence=None,
            tracked_views=d["tracked_views"],
            reference_sha256=d["own_reference_sha256"],
            mode_after=d["mode_after"],
            reason=d["reason_after"],
            action=by_prediction.get(pred["prediction_id"]),
            model_s=d["inference_s"],
            model_memory=native["memory"],
            timing=native["timing"],
            scan_detail=d["capture_scan_detail"],
            capture_guard=d["capture_guard"],
        )
        rows.append(row)
    poses = [*grid.values(), ep["final_pose"]]
    flags = [arrival(p, target)[0] for p in poses]
    strict = ep["evaluation"]
    recalculated = score(ep["final_pose"], target)
    if strict["arrived_at"] != recalculated["arrived_at"] or not math.isclose(
        strict["distance_m"], recalculated["distance_m"], abs_tol=1e-12
    ):
        raise ValueError("terminal score changed")
    geometry = [score(p, target) for p in poses]
    wrong = sorted({s["wrong_object"] for s in geometry if s["wrong_object"]})
    result_events = [
        item for ev in ep["events"] if ev["type"] == "result" for item in ev["result"]["events"]
    ]
    hazards = sum(bool(i.get("nominal_turn_cleared_but_drift_risk")) for i in result_events)
    contacts = sum(bool(i.get("swept_collision_rejected")) for i in result_events)
    # Evaluate the centered nominal sweep independently of the realized drift. This
    # estimates whether up to 12 cm of unmodeled translation could bring the proxy into
    # contact on an otherwise accepted turn. It never changes a guard or any action.
    centered_gaps = []
    requests = {
        e["ticket"]["request_id"]: e["ticket"] for e in ep["events"] if e["type"] == "episode_dispatch"
    }
    for event in ep["events"]:
        if event["type"] != "result":
            continue
        res = event["result"]
        evidence = next((v for v in res["events"] if "nominal_guard_pass_ticks" in v), None)
        ticket = requests[res["request_id"]]
        if (
            not evidence
            or not evidence["nominal_guard_pass_ticks"]
            or ticket["action"]["type"] != "turn"
        ):
            continue
        obs = ticket["proposal"]["identity"]["pose"]
        angle = res["measured_progress"] * (1 if ticket["action"]["direction"] == "left" else -1)
        n = max(1, math.ceil(abs(angle) / math.radians(2)))
        gap = 0.16
        for f in np.linspace(0, 1, n + 1):
            room.room.place([obs["x_m"], obs["y_m"], obs["yaw_rad"] + f * angle])
            gap = min(gap, room.room.clearance())
        centered_gaps.append(gap)
        row = next(r for r in rows if r["decision"] == ticket["proposal"]["identity"]["prediction_id"])
        row["nominal_sweep_surface_gap_m"] = gap
        row["nominal_sweep_possible_contact_under_12cm_drift"] = gap <= 0.12 + 0.45 * math.radians(1)
    ref_fails = sum(r["evidence"] == "reference_inconclusive_seek_view" for r in rows)
    turns = [a for a in actions if a["mode"] == "SEARCH" and a["direction"] in ("left", "right")]
    forward = [a for a in actions if a["direction"] == "forward"]
    discovered = next((i for i, r in enumerate(rows) if r["marked_object"] == target), None)
    identified = next(
        (i for i, r in enumerate(rows) if r["enrolled"] and r["marked_object"] == target), None
    )
    supported = next(
        (
            i
            for i, r in enumerate(rows)
            if r["evidence_status"] == "supported" and r["marked_object"] == target
        ),
        None,
    )
    before = {r["decision"] for r in rows[:discovered]} if discovered is not None else set(by_prediction)
    events = Counter(ev["type"] for ev in ep["events"])
    reasons = [state["reason"], *[a["reason"] for a in actions]]
    symptoms = set().union(*(families(x) for x in reasons))
    if discovered is None:
        symptoms.add("recognition" if any(r["target_samples"] for r in rows) else "search")
    if discovered is not None and supported is None:
        symptoms.add("grounding")
    if ref_fails or any(r["evidence"] == "tracked_instance_heading" for r in rows):
        symptoms.add("identity tracking")
    if any(r["enrolled"] and r["marked_object"] != target for r in rows) or strict["wrong_object"]:
        symptoms.add("wrong-target approach")
    if not any(flags) and forward and not strict["success"]:
        symptoms.add("insufficient motion")
    if state["outcome"] == "MODEL_STOPPED_ARRIVAL_UNVERIFIED" and not any(flags):
        symptoms.add("premature stopping")
    if state["outcome"] == "EPISODE_DEADLINE":
        symptoms.add("deadline")
    if state["outcome"] == "MOVE_BUDGET_EXHAUSTED":
        symptoms.add("move-budget exhaustion")
    refusals = {a["prediction_id"]: families(a["reason"]) for a in actions}
    refusals.setdefault(rows[-1]["decision"], set()).update(families(state["reason"]))
    ended = families(state["reason"])
    if strict["success"]:
        diagnosis = "strict arrival"
    elif strict["wrong_object"]:
        diagnosis = "wrong-target approach"
    elif ended:
        diagnosis = sorted(ended)[0]
    elif any(flags):
        diagnosis = "approximate arrival only"
    elif discovered is None:
        diagnosis = "recognition" if "recognition" in symptoms else "search"
    elif supported is None:
        diagnosis = "grounding"
    elif "premature stopping" in symptoms:
        diagnosis = "premature stopping"
    elif state["outcome"] in ("MOVE_BUDGET_EXHAUSTED", "EPISODE_DEADLINE"):
        diagnosis = "move-budget exhaustion" if "move-budget exhaustion" in symptoms else "deadline"
    elif "identity tracking" in symptoms:
        diagnosis = "identity tracking"
    elif "insufficient motion" in symptoms:
        diagnosis = "insufficient motion"
    else:
        diagnosis = state["reason"]
    summary = dict(
        case=case["id"],
        condition=case["condition"],
        target=target,
        search_side=case["search_side"],
        strict=int(strict["success"]),
        approximate=int(any(flags)),
        approximate_terminal=int(flags[-1]),
        wrong_terminal=strict["wrong_object"] or "",
        wrong_ever=",".join(wrong),
        initial_visible=int(rows[0]["target_samples"] > 0),
        initial_fraction=rows[0]["fraction"],
        ever_visible=int(any(r["target_samples"] for r in rows)),
        discovered=int(discovered is not None),
        first_correct_mark=rows[discovered]["decision"] if discovered is not None else "",
        correct_enrollment=int(identified is not None),
        correct_supported=int(supported is not None),
        wrong_enrollment=int(any(r["enrolled"] and r["marked_object"] != target for r in rows)),
        searches_to_discovery=sum(t["prediction_id"] in before for t in turns)
        if discovered is not None
        else None,
        search_turns=len(turns),
        search_directions=",".join(t["direction"] for t in turns),
        forward_steps=len(forward),
        approach_decisions=sum(a["mode"] == "APPROACH" for a in actions),
        decisions=len(rows),
        moves=len(actions),
        native_stops=sum(r["native_stop"] for r in rows),
        terminal_native_stop=int(rows[-1]["native_stop"]),
        stop_overrides=events["native_stop_overridden"],
        inconclusive=ref_fails,
        reenrollments=events["episode_autonomous_reenrollment"],
        memory_episodes=int(any(r["remembered_xy_m"] is not None for r in rows)),
        area_refusals=sum("inspected area" in f for f in refusals.values()),
        clearance_refusals=sum("clearance rejection" in f for f in refusals.values()),
        near_contact_turns=sum(g <= 0.12 + 0.45 * math.radians(1) for g in centered_gaps),
        realized_path_proximity_turns=hazards,
        swept_collision_rejections=contacts,
        initial_distance_m=geometry[0]["distance_m"],
        minimum_distance_m=min(s["distance_m"] for s in geometry),
        final_distance_m=strict["distance_m"],
        final_facing=strict["facing"] or "",
        final_heading_error_deg=arrival(ep["final_pose"], target)[1],
        path_m=sum(math.dist(a[:2], b[:2]) for a, b in zip(poses, poses[1:])),
        sim_s=ep["sim_time_s"],
        median_model_s=median(r["model_s"] for r in rows),
        termination=state["outcome"],
        reason=state["reason"],
        diagnosis=diagnosis,
        symptoms="; ".join(sorted(symptoms)),
    )
    return summary, rows, ep


def panel(root, dest, summary, rows, ep):
    import base64

    def embed(img):
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise OSError("panel encoding")
        return '<img src="data:image/jpeg;base64,' + base64.b64encode(data).decode() + '">'

    def scene_map():
        im = np.full((310, 430, 3), 248, np.uint8)

        def xy(x, y):
            return (round(190 + 72 * x), round(145 - 61 * y))

        for name, (x, y, w, d, _) in OBJECTS.items():
            p, q = xy(x, y + w / 2), xy(x + d, y - w / 2)
            cv2.rectangle(im, p, q, (100, 185, 110) if name == "dishwasher" else (204, 207, 209), -1)
            if name in ("dishwasher", "fridge", "bin", "stove"):
                cv2.putText(im, name, p, 0, 0.38, (40, 40, 40), 1)
        points = [r["pose"] for r in ep["camera_grid"]] + [ep["final_pose"]]
        cv2.polylines(im, [np.array([xy(*p[:2]) for p in points])], False, (170, 75, 40), 2)
        for p in (points[0], points[-1]):
            x, y, a = p
            cv2.arrowedLine(
                im, xy(x, y), xy(x + 0.35 * math.cos(a), y + 0.35 * math.sin(a)), (28, 80, 200), 2
            )
        return im

    title = f"{ep['case']['id']} · {summary['diagnosis']}"
    body = [
        "<!doctype html><meta charset=utf-8><style>body{font:16px system-ui;max-width:1100px;margin:32px auto}section{display:flex;flex-wrap:wrap;gap:16px}figure{margin:0 0 16px;max-width:448px}img{max-width:100%}small{color:#444}</style>",
        "<h1>" + html.escape(title) + "</h1><p>" + html.escape(ep["grant"]["instruction"]) + "</p>",
        f"<p>Strict {summary['strict']} · Approximate {summary['approximate']} · {html.escape(summary['termination'])} · {html.escape(summary['reason'])}</p>",
        "<figure>"
        + embed(scene_map())
        + "<figcaption>Evaluator map, actual path and start/end headings.</figcaption></figure><section>",
    ]
    for r in rows:
        im = cv2.imread(str(root / r["input"]))
        if r["mark_uv"]:
            x, y = r["mark_uv"]
            cv2.drawMarker(
                im, (round(x * 448 - 0.5), round(y * 256 - 0.5)), (0, 238, 255), cv2.MARKER_CROSS, 16, 2
            )
        action = r["action"]
        label = (
            f"{action['mode']} {action['direction']} {action['measured']} {action['unit']}"
            if action
            else r["reason"]
        )
        body.extend(
            [
                "<figure>" + embed(im),
                "<figcaption>" + html.escape(f"{r['decision']} · {label}"),
                "<br><small>"
                + html.escape(
                    f"Mark {r['marked_object']} · target {r['fraction']:.1%} of grid · native STOP {r['native_stop']} · {r['evidence']} · {r['model_s']:.2f} s"
                )
                + "</small></figcaption></figure>",
            ]
        )
    dest.write_text("\n".join([*body, "</section>"]))


def archive_audit(base):
    spec = load(base / "manifest.json")
    arm = spec["arm"]
    expected = LEGACY if arm == "legacy10" else CURRENT
    if (
        spec["source"]["policy"]["commit"] != expected
        or spec["cases"] != matrix(arm)
        or (spec["checkpoint"], spec["upstream"]) != (CHECKPOINT, UPSTREAM)
    ):
        raise ValueError("unexpected declared cases or production identity")
    for item in spec["source"].values():
        if "sha256" not in item:
            continue
        if item["dirty"]:
            raise ValueError("dirty scored checkout")
        for path, digest in item["sha256"].items():
            if sha(git(ROOT, "show", item["commit"] + ":" + path)) != digest:
                raise ValueError(f"archived source hash differs from Git: {path}")
    return verify_archives(base, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--audit-core", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dest", type=Path, help="new private report directory")
    p.add_argument("--arm", choices=ARMS, action="append")
    p.add_argument(
        "--append-new-arms",
        action="store_true",
        help="add explicitly named, previously unreviewed arms to an existing private report",
    )
    args = p.parse_args()
    if args.audit_core:
        print(json.dumps(archive_audit(args.run)))
        return
    if args.dest is None:
        p.error("--dest must be a fresh private directory")
    arms = args.arm or list(ARMS)
    if args.append_new_arms:
        if not args.arm or not args.dest.is_dir():
            p.error("--append-new-arms needs an existing report directory and explicit arms")
        if len(set(arms)) != len(arms) or any((args.dest / arm).exists() for arm in arms):
            p.error("a requested arm has already been reviewed")
    else:
        args.dest.mkdir(parents=True, exist_ok=False)
    for arm in arms:
        base = args.run / arm
        spec = load(base / "manifest.json")
        if spec["smoke"] or spec["arm"] != arm:
            raise ValueError("unexpected arm or smoke archive")
        # Byte-exact score reconstruction uses the same NumPy as collection; mesh attribution
        # runs here in the already-installed MuJoCo interpreter.
        core = Path(os.environ["GO2_WORKSPACE"]) / "envs/core/bin/python"
        check = json.loads(subprocess.check_output([str(core), __file__, str(base), "--audit-core"]))
        dest = args.dest / arm
        dest.mkdir()
        write(dest / "archive-check.json", check)
        table = []
        with closing(
            Kitchen(ROOT / "configs/go2_front_camera_calibration.yaml", spec["cases"][0]["appearance"])
        ) as kitchen:
            evaluator = CameraEvidence(kitchen)
            for case in spec["cases"]:
                root = base / case["id"]
                identity = load(base / load(root / "model_session.json")["worker"] / "model.json")
                model_identity(identity)
                row, decisions, ep = analyze_episode(root, evaluator)
                table.append(row)
                write(
                    dest / (case["id"] + ".json"),
                    dict(
                        summary=row,
                        decisions=decisions,
                        initial_pose=case["pose"],
                        final_pose=ep["final_pose"],
                    ),
                )
                panel(root, dest / (case["id"] + ".html"), row, decisions, ep)
        with (dest / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, table[0].keys())
            writer.writeheader()
            writer.writerows(table)
        print(arm, check, flush=True)


if __name__ == "__main__":
    main()
