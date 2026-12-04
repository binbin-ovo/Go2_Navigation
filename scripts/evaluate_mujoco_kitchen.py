"""Run the real offline LightNav worker and five-move policy in a static kitchen."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import platform

import cv2
import numpy as np
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

from go2_perception.vln.episodes import file_sha256
from go2_perception.vln.kitchen_episode import run_episode, wait_for_worker
from go2_perception.vln.kitchen_scene import TARGETS, kitchen_xml, score, starts
from go2_perception.vln.kitchen_renderer import RenderProcess
from go2_perception.vln.shadow import write_json
from go2_perception.vln.shadow_worker import ProcessWorker
from go2_perception.vln.supervised import MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "configs/go2_front_camera_calibration.yaml"
SOURCE = "3015508b70fb6e30bbd66701e94c9b916dcb8df8"


def design(seed, count, noise):
    from hashlib import sha256

    return dict(
        schema="go2-kitchen-bench-v1",
        base="680e42c474d54d5507473c6a6c16489e6b386a03",
        seed=seed,
        per_target=count,
        disc_noise=noise,
        checkpoint=MODEL_REVISION,
        upstream=SOURCE,
        sensor_model="uniform_elevation_-45_to_8.75_deg_at_0.25deg_v2",
        implementation_sha256={
            path: file_sha256(ROOT / path)
            for path in (
                "src/go2_perception/vln/kitchen_scene.py",
                "src/go2_perception/vln/kitchen_episode.py",
                "src/go2_perception/vln/kitchen_renderer.py",
                "src/go2_perception/vln/five_move.py",
                "src/go2_perception/vln/episode_app.py",
                "src/go2_perception/vln/episode_grounding.py",
                "src/go2_perception/navigation.py",
                "hardware/supervised_guards.py",
                "configs/pretrained_vln.yaml",
            )
        },
        scene_sha256=sha256(kitchen_xml().encode()).hexdigest(),
        calibration_sha256=file_sha256(CALIBRATION),
        motion="kinematic piecewise linear response; +4 to +5 deg yaw per forward step",
        success="terminal head within 0.50 m of target footprint and it is the first named footprint on the heading ray",
        controller=dict(
            max_moves=10,
            sim_deadline_s=360,
            area_radius_m=3,
            alignment_deg=15,
            causal_camera_hz=4,
            context="anchor2_recent6_actual_time_v1",
        ),
        cases=starts(seed, count),
    )


def verify_archives(out, spec):
    """Recheck the published metric and native evidence without a renderer or model."""
    from go2_perception.vln.bounded_context import select_context, validate_context

    if file_sha256(CALIBRATION) != spec["calibration_sha256"]:
        raise ValueError("scored camera calibration changed")
    for name, expected in spec["implementation_sha256"].items():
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


def summarize(out, design):
    rows = []
    for case in design["cases"]:
        f = out / case["id"] / "episode.json"
        if not f.exists():
            continue
        e = json.loads(f.read_bytes())
        if e["case"] != case:
            raise ValueError("completed episode does not match manifest")
        state, geo = e["result"], e["evaluation"]
        ds = e["decisions"]
        if score(e["final_pose"], case["target"]) != geo or len(state["attempts"]) != state["moves"]:
            raise ValueError("stored score or move count disagrees with archived trace")
        groundings = [
            d["grounding"]
            for d in ds
            if d["grounding"] and d["grounding"]["prediction_id"] == d["prediction"]["prediction_id"]
        ]
        reasons = Counter(g["method"] for g in groundings)
        rows.append(
            dict(
                case=case["id"],
                target=case["target"],
                success=int(geo["success"]),
                wrong_object=geo["wrong_object"] or "",
                facing=geo["facing"] or "",
                final_head_distance_m=round(geo["distance_m"], 4),
                outcome=state["outcome"],
                reason=state["reason"],
                moves=state["moves"],
                decisions=len(ds),
                sim_s=round(e["sim_time_s"], 3),
                wall_s=round(e["wall_time_s"], 3),
                ever_grounded=state["target_found"],
                feature_shortfalls=sum(
                    g.get("positive_reference", {}).get("reason") == "too_few_mutual_matches"
                    for g in groundings
                ),
                absent_views=sum(g["native_visibility"] == "reported_absent" for g in groundings),
                search_only=bool(state["attempts"])
                and all(a["mode"] == "SEARCH" for a in state["attempts"]),
                reason_family=state["reason"].split(":", 1)[0],
                native_stops=sum(bool(d["prediction"]["native_stop"]) for d in ds),
                overridden_stops=sum(v["type"] == "native_stop_overridden" for v in e["events"]),
                heading_tracks=reasons["tracked_instance_heading"],
                inconclusive_views=reasons["reference_inconclusive_seek_view"],
                search_moves=sum(a["mode"] == "SEARCH" for a in state["attempts"]),
                final_step=sum(
                    event["selection"]["reason"] == "final_approach_step"
                    for event in e["events"]
                    if event["type"] == "episode_dispatch"
                ),
                model_wall_s=round(sum(d["inference_s"] for d in ds), 3),
            )
        )
    if not rows:
        raise ValueError("no completed episode archives")
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Kitchen evaluation",
        "",
        f"{len(rows)}/{len(design['cases'])} declared episodes completed.",
        "",
        "| Target | Success / completed | Rate | Wrong object | Median final head distance |",
        "|---|---:|---:|---:|---:|",
    ]
    for target in TARGETS:
        group = [r for r in rows if r["target"] == target]
        if group:
            n = sum(r["success"] for r in group)
            lines.append(
                f"| {target} | {n}/{len(group)} | {n / len(group):.0%} | "
                f"{sum(bool(r['wrong_object']) for r in group)} | "
                f"{median(r['final_head_distance_m'] for r in group):.2f} m |"
            )
    lines += ["", "Terminal outcomes among geometric failures", ""]
    failures = Counter((r["outcome"], r["reason_family"]) for r in rows if not r["success"])
    lines += [f"- {n} × {outcome} ({reason})" for (outcome, reason), n in failures.most_common()]
    lines.extend(
        [
            "",
            "Observed policy behavior",
            "",
            "| Target | Native STOPs | STOP overrides | Final steps | Feature shortfalls | Heading tracks | SEARCH-only episodes |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for target in TARGETS:
        group = [r for r in rows if r["target"] == target]
        if group:
            counts = [
                str(sum(r[key] for r in group))
                for key in (
                    "native_stops",
                    "overridden_stops",
                    "final_step",
                    "feature_shortfalls",
                    "heading_tracks",
                    "search_only",
                )
            ]
            lines.append("| " + " | ".join([target, *counts]) + " |")
    lines += [
        "",
        "Geometric arrival is evaluated at termination. Autonomous visual enrollment can select the wrong instance.",
        "All observations follow kinematic motion in one rendered kitchen.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, help="new run name within GO2_WORKSPACE/runs/mujoco_bench"
    )
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--per-target", type=int, default=20)
    parser.add_argument(
        "--disc-noise", action="store_true", help="add 3–7 side returns on 15% of 4 Hz scan ticks"
    )
    parser.add_argument(
        "--resume", action="store_true", help="skip completed episodes under the identical declaration"
    )
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--verify-archives",
        action="store_true",
        help="check every declared episode and its bound images in report-only mode",
    )
    args = parser.parse_args()
    if any(os.getenv(v, "0") != "0" for v in ("GO2_HARDWARE", "GO2_SUPERVISED_LIVE")):
        parser.error("disable both hardware opt-ins for this offline experiment")
    if (
        not args.run
        or args.run in (".", "..")
        or Path(args.run).name != args.run
        or args.per_target < 1
        or args.seed < 0
    ):
        parser.error("supply a simple run name, positive count and nonnegative seed")
    workspace = Path(os.environ["GO2_WORKSPACE"]).resolve()
    parent = workspace / "runs/mujoco_bench"
    out = parent / args.run
    manifest = out / "manifest.json"
    spec = design(args.seed, args.per_target, args.disc_noise)
    if args.report_only:
        recorded = json.loads(manifest.read_bytes())
        if args.verify_archives:
            print(json.dumps(verify_archives(out, recorded)), flush=True)
        summarize(out, recorded)
        return
    if args.verify_archives:
        parser.error("--verify-archives requires --report-only")
    out.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        if json.loads(manifest.read_bytes()) != spec:
            raise ValueError("resume would change declared matrix")
    else:
        write_json(manifest, spec)
    cv2.setNumThreads(1)
    fixture = json.loads((ROOT / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())
    pending = [case for case in spec["cases"] if not (out / case["id"] / "episode.json").is_file()]
    if pending:
        # Fresh worker archive for each invocation, including resumes; previous outputs are retained.
        from tempfile import mkdtemp

        session = Path(mkdtemp(prefix="invocation-", dir=out)) / "worker"
        with (
            closing(RenderProcess(workspace / "envs/model/bin/python", CALIBRATION)) as room,
            closing(
                ProcessWorker(
                    python=workspace / "envs/model/bin/python",
                    assets=workspace / "weights/lightnav",
                    config=ROOT / "configs/pretrained_vln.yaml",
                    device="mps",
                    output=session,
                    preparation_mode="cached",
                    tensor_evidence="skip",
                    episode_context=True,
                )
            ) as worker,
        ):
            wait_for_worker(worker, startup=True)
            ident = json.loads((session / "model.json").read_bytes())
            if (
                ident["checkpoint"] != MODEL_REVISION
                or ident["upstream_code"] != SOURCE
                or not ident["processor"]
            ):
                raise ValueError("wrong cached model, upstream or processor")
            write_json(
                session / "bench_runtime.json",
                dict(
                    renderer=room.versions,
                    core=dict(
                        python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__
                    ),
                ),
            )
            for case in pending:
                folder = out / case["id"]
                if folder.exists():
                    i = 1
                    while (out / f"{case['id']}.incomplete-{i}").exists():
                        i += 1
                    folder.rename(out / f"{case['id']}.incomplete-{i}")
                folder.mkdir()
                write_json(folder / "model_session.json", dict(worker=str(session.relative_to(out))))
                print(f"Start {case['id']}", flush=True)
                t = monotonic()
                e = run_episode(case, room, folder, worker, fixture, noise=args.disc_noise)
                print(
                    f"{case['id']} {e['result']['outcome']} success={e['evaluation']['success']} "
                    f"moves={e['result']['moves']} {monotonic() - t:.1f}s",
                    flush=True,
                )
    summarize(out, spec)
    print(out / "report.md", flush=True)


if __name__ == "__main__":
    main()
