"""Compare accepted decision-time geometry snapshots on the recorded December 5 starts and in MuJoCo."""

import argparse
from collections import Counter
import json
from pathlib import Path

# Published counted, filmed trials. The left sweep is a distinct physical condition.
PHYSICAL = {
    "physical B, 52aac36": ["FXOFsd", "57zfyd", "UGafPs", "3AXpHX", "fnUiN8"],
    "physical C, left, 52aac36": ["dkLzK0"],
    "physical C, right, mixed": ["NPQzXS", "cAlDz5", "S0EjNp", "6HQcJp"],
    "physical C, right, final behavior (subset)": ["S0EjNp", "6HQcJp"],
}


def measurements(events):
    seen = set()
    for event in events:
        if event.get("type") != "episode_observation":
            continue
        identity = event["proposal"]["identity"]
        key = (identity["prediction_id"], identity["observation_id"])
        if key in seen:
            continue
        seen.add(key)
        geo = identity["geometry"]
        disc = geo.get("observed_turn_disc")
        yield dict(
            radius_m=disc["radius_m"] if disc else None,
            obstacle_returns=disc["obstacle_returns"] if disc else None,
            floor=disc["floor_returns"] if disc else None,
            available=geo.get("available"),
        )


def counts(rows):
    seen = [s for s in rows if s["obstacle_returns"] is not None]
    return dict(
        accepted_views=len(rows),
        with_disc=len(seen),
        above_five=sum(s["obstacle_returns"] > 5 for s in seen),
        floor_below_two=sum(s["floor"] < 2 for s in seen),
        unavailable_geometry=sum(not s["available"] for s in rows),
        radii_m=dict(Counter(str(s["radius_m"]) for s in seen)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("--physical-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = {}
    for group, ids in PHYSICAL.items():
        rows = []
        for trial in ids:
            folder = args.physical_root / f"trial-{trial}" / "session"
            summary = json.loads((folder / "episode_summary.json").read_bytes())
            if summary["state"] != "TERMINAL" or summary["target"] != "dishwasher":
                raise ValueError("trial identity or completion mismatch")
            with (folder / "executor/executor_events.jsonl").open() as f:
                rows.extend(measurements(json.loads(line) for line in f))
        result[group] = dict(episodes=len(ids), **counts(rows))
    cases = json.loads((args.primary / "manifest.json").read_bytes())["cases"]
    for condition in ("A", "B", "C"):
        rows = []
        group = [c for c in cases if c["condition"] == condition]
        for case in group:
            ep = json.loads((args.primary / case["id"] / "episode.json").read_bytes())
            rows.extend(measurements(ep["events"]))
        result["sim " + condition] = dict(episodes=len(group), **counts(rows))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
