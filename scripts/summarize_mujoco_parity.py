"""Summarize all frozen arms and export two synthetic review panels selected in declaration order."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from review_mujoco_parity import ARMS, OBJECTS, load, write


def count(group, key):
    return sum(int(row[key]) for row in group)


def draw_sheet(base, review, identifier, dest):
    """Use only archived simulation inputs, never the private physical reference folder."""
    ep = load(base / identifier / "episode.json")
    measurements = load(review / (identifier + ".json"))
    if ep["case"]["id"] != identifier or ep["grant"]["operator"] != "sim_autonomous":
        raise ValueError("synthetic case identity required")
    records = measurements["decisions"]
    ordered = list(dict.fromkeys((0, (len(records) - 1) // 2, len(records) - 1)))
    cards = []
    for idx in ordered:
        d = records[idx]
        im = cv2.imread(str(base / identifier / d["input"]))
        if im is None or im.shape[:2] != (256, 448):
            raise ValueError("missing native view")
        if d["mark_uv"]:
            x, y = d["mark_uv"]
            cv2.drawMarker(
                im, (round(448 * x - 0.5), round(256 * y - 0.5)), (0, 230, 255), cv2.MARKER_CROSS, 18, 2
            )
        caption = np.full((58, 448, 3), 241, np.uint8)
        action = d["action"]
        title = f"{action['mode']} {action['direction']}" if action else d["mode_after"]
        for n, label in enumerate(
            (
                f"{d['decision']}     {title}",
                f"Mark: {d['marked_object'] or 'none'}     Native STOP: {d['native_stop']}",
            )
        ):
            cv2.putText(caption, label, (10, 23 + 23 * n), 0, 0.57, (40, 40, 40), 1, cv2.LINE_AA)
        cards.append(np.vstack((im, caption)))
    map_img = np.full((314, 448, 3), 244, np.uint8)

    def xy(x, y):
        return (round(195 + 58 * x), round(100 - 50 * y))

    for name, (x, y, w, d, _) in OBJECTS.items():
        p, q = xy(x, y + w / 2), xy(x + d, y - w / 2)
        cv2.rectangle(map_img, p, q, (125, 194, 130) if name == "dishwasher" else (198, 205, 210), -1)
    points = [g["pose"] for g in ep["camera_grid"]] + [ep["final_pose"]]
    cv2.polylines(
        map_img, [np.array([xy(*p[:2]) for p in points])], False, (170, 80, 45), 2, cv2.LINE_AA
    )
    for x, y, a in (points[0], points[-1]):
        cv2.arrowedLine(
            map_img, xy(x, y), xy(x + 0.4 * np.cos(a), y + 0.4 * np.sin(a)), (40, 80, 193), 2
        )
    cv2.putText(map_img, "dishwasher", xy(1.82, 0.5), 0, 0.47, (34, 78, 35), 1, cv2.LINE_AA)
    summary = measurements["summary"]
    for j, word in enumerate(
        (
            f"Evaluator path     {identifier}",
            f"Strict {summary['strict']}    Approximate {summary['approximate']}",
            f"Final head distance {summary['final_distance_m']:.2f} m",
        )
    ):
        cv2.putText(map_img, word, (12, 251 + j * 23), 0, 0.57, (32, 40, 40), 1, cv2.LINE_AA)
    while len(cards) < 3:
        cards.append(np.full((314, 448, 3), 244, np.uint8))
    all_cards = np.vstack((np.hstack(cards[:2]), np.hstack((cards[2], map_img))))
    if not cv2.imwrite(str(dest), all_cards, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError("panel write failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("--dest", required=True, type=Path)
    args = p.parse_args()
    arms = {}
    for arm in ARMS:
        with (args.review / arm / "episodes.csv").open() as f:
            rows = list(csv.DictReader(f))
        declared = load(args.run / arm / "manifest.json")["cases"]
        if [r["case"] for r in rows] != [r["id"] for r in declared] or len(rows) != 3 * ARMS[arm]:
            raise ValueError(f"incomplete arm {arm}")
        arms[arm] = rows
    args.dest.mkdir(parents=True, exist_ok=False)
    comparisons = []
    controls = {
        "current10": "primary",
        "legacy10": "current10",
        "ideal": "primary",
        "original": "primary",
        "flat": "primary",
    }
    for arm, baseline in controls.items():
        index = {r["case"]: r for r in arms[baseline]}
        a = load(args.run / arm / "manifest.json")
        b = load(args.run / baseline / "manifest.json")
        other = {c["id"]: c for c in b["cases"]}
        observed = []
        for c, row in zip(a["cases"], arms[arm]):
            ref = other[c["id"]]
            differing = {k for k in c if ref[k] != c[k]}
            allowed = {
                "current10": {"max_moves"},
                "legacy10": set(),
                "ideal": {"lidar"},
                "original": {"motion"},
                "flat": {"appearance"},
            }[arm]
            if differing != allowed:
                raise ValueError(f"unmatched case {arm} {c['id']}")
            base_row = index[c["id"]]
            initial = []
            for path in (args.review / arm, args.review / baseline):
                initial.append(load(path / (c["id"] + ".json"))["decisions"][0])
            identical = initial[0]["input_sha256"] == initial[1]["input_sha256"]
            histories = []
            native = []
            for folder in (args.run / arm, args.run / baseline):
                request = folder / c["id"] / "decision-01"
                job = load(request / "job.json")
                histories.append(
                    (
                        job["instruction"],
                        job["decision_time_s"],
                        job["clock_epoch"],
                        [(f["observation_s"], f["available_s"], f["sha256"]) for f in job["frames"]],
                    )
                )
                result = load(request / "native/result.json")
                native.append(
                    (
                        result["native_selected_frame_indices"],
                        result["rvq_codes"],
                        result["waypoints"],
                        result["decoder_stop"],
                        result["native_output"],
                    )
                )
            same_history = histories[0] == histories[1]
            if arm != "flat" and not (identical and same_history):
                raise ValueError(
                    "same start produced different initial native pixels or causal input history"
                )
            observed.append(
                dict(
                    case=c["id"],
                    condition=c["condition"],
                    changed=int(row["strict"]) - int(base_row["strict"]),
                    strict=int(row["strict"]),
                    baseline_strict=int(base_row["strict"]),
                    approximate=int(row["approximate"]),
                    baseline_approximate=int(base_row["approximate"]),
                    same_initial_native_image=identical,
                    same_first_bound_history=same_history,
                    same_first_native_chunk=native[0] == native[1],
                    same_first_native_output=initial[0]["native_output"] == initial[1]["native_output"],
                )
            )
        comparisons.append(dict(arm=arm, baseline=baseline, pairs=observed))
    aggregate = []
    for arm, rows in arms.items():
        for name in ("A", "B", "C"):
            group = [r for r in rows if r["condition"] == name]
            decisions = [
                d for r in group for d in load(args.review / arm / (r["case"] + ".json"))["decisions"]
            ]
            series = [d["model_s"] for d in decisions]
            gross = [int(r["searches_to_discovery"]) for r in group if r["searches_to_discovery"]]
            out = dict(arm=arm, condition=name, n=len(group))
            totals = (
                "strict",
                "approximate",
                "approximate_terminal",
                "initial_visible",
                "ever_visible",
                "discovered",
                "correct_enrollment",
                "correct_supported",
                "wrong_enrollment",
                "forward_steps",
                "approach_decisions",
                "search_turns",
                "decisions",
                "moves",
                "native_stops",
                "terminal_native_stop",
                "stop_overrides",
                "inconclusive",
                "reenrollments",
                "memory_episodes",
                "area_refusals",
                "clearance_refusals",
                "near_contact_turns",
                "realized_path_proximity_turns",
                "swept_collision_rejections",
            )
            out.update({k: count(group, k) for k in totals})
            out.update(
                marked_decisions=sum(d["mark_uv"] is not None for d in decisions),
                correct_marks=sum(d["marked_object"] == "dishwasher" for d in decisions),
                visible_decisions=sum(d["target_samples"] > 0 for d in decisions),
                opos_zero_while_visible=sum(
                    d["target_samples"] > 0 and d["opos_zero"] for d in decisions
                ),
                marked_objects=dict(
                    Counter(d["marked_object"] for d in decisions if d["marked_object"])
                ),
                correct_first_marks=sum(
                    load(args.review / arm / (r["case"] + ".json"))["decisions"][0]["marked_object"]
                    == "dishwasher"
                    for r in group
                ),
                strict_and_native_stop=sum(
                    int(r["strict"]) and int(r["terminal_native_stop"]) for r in group
                ),
                strict_and_app_stop=sum(
                    int(r["strict"]) and r["termination"] == "MODEL_STOPPED_ARRIVAL_UNVERIFIED"
                    for r in group
                ),
                strict_at_guard_end=sum(
                    int(r["strict"])
                    and r["termination"] in ("BLOCKED_OR_NO_USEFUL_ACTION", "SENSOR_OR_CONTROL_FAILURE")
                    for r in group
                ),
                wrong_terminal=sum(bool(r["wrong_terminal"]) for r in group),
                median_search_turns=median(int(r["search_turns"]) for r in group),
                median_turns_to_discovery=median(gross) if gross else None,
                episodes_forward=sum(int(r["forward_steps"]) > 0 for r in group),
                median_final_m=median(float(r["final_distance_m"]) for r in group),
                median_final_heading_error_deg=median(
                    float(r["final_heading_error_deg"]) for r in group
                ),
                median_model_s=median(series),
                p95_model_s=float(np.percentile(series, 95)),
                measured_worker_over_3s=sum(t > 3.0 for t in series),
                max_mps_allocated_bytes=max(d["model_memory"]["mps_allocated_bytes"] for d in decisions),
                max_mps_driver_bytes=max(d["model_memory"]["mps_driver_bytes"] for d in decisions),
                max_worker_peak_rss_bytes=max(
                    d["model_memory"]["process_lifetime_peak_rss_bytes"] for d in decisions
                ),
                diagnoses=dict(Counter(r["diagnosis"] for r in group)),
                outcomes=dict(Counter(r["termination"] for r in group)),
                wrong_objects=dict(Counter(r["wrong_terminal"] for r in group if r["wrong_terminal"])),
                terminal_reasons=dict(Counter(r["reason"].split(":")[0] for r in group)),
            )
            aggregate.append(out)
    reports = {arm: load(args.review / arm / "archive-check.json") for arm in arms}
    write(
        args.dest / "comparison.json", dict(arms=aggregate, paired=comparisons, archive_checks=reports)
    )
    lines = [
        "| Arm | Start | Strict | Approximate ever | Wrong terminal | Found by mark | Search turns (median) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in aggregate:
        n = g["n"]
        lines.append(
            f"| {g['arm']} | {g['condition']} | {g['strict']}/{n} | {g['approximate']}/{n} | "
            f"{g['wrong_terminal']}/{n} | {g['discovered']}/{n} | {g['median_search_turns']} |"
        )
    (args.dest / "comparison.md").write_text("\n".join(lines) + "\n")
    for outcome, label in ((1, "success"), (0, "failure")):
        r = next((r for r in arms["primary"] if int(r["strict"]) == outcome), None)
        if r:
            draw_sheet(
                args.run / "primary",
                args.review / "primary",
                r["case"],
                args.dest / f"{label}-{r['case']}.jpg",
            )
    print(args.dest / "comparison.md")


if __name__ == "__main__":
    main()
