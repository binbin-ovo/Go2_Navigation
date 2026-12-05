"""Create a private reference sheet from saved physical and simulated native RGB inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

# The first exposure in each independently collected physical start condition.
REFERENCES = (("A", "EjHZfq"), ("B", "FXOFsd"), ("C", "6HQcJp"))


def source(request):
    native = json.loads((request / "native/result.json").read_bytes())
    snap = json.loads((request / "snapshot.json").read_bytes())
    plan = snap["bounded_context"]
    indices = native["native_selected_frame_indices"]
    if native["status"] != "decoded" or indices != plan["source_indices"]:
        raise ValueError("unbound native input")
    path = request / "native" / f"input_{indices[-1]:04d}.png"
    image = cv2.imread(str(path))
    if image is None or image.shape != (256, 448, 3):
        raise ValueError("unexpected native image")
    view = snap["history"][-1]["rectification"]["view"]
    if not view["rectified"] or view["crop_xywh"] != [0, 0, 1280, 720]:
        raise ValueError("unexpected source view")
    return image, dict(
        file=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        stamp=snap["current_source"]["observation_s"],
        K=view["K"],
        rectified_wh=view["size_wh"],
        native_wh=[448, 256],
        crop_xywh=view["crop_xywh"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-root", required=True, type=Path)
    p.add_argument("--primary-arm", required=True, type=Path)
    p.add_argument("--private-dest", required=True, type=Path)
    args = p.parse_args()
    rows, records = [], []
    for condition, trial in REFERENCES:
        a, meta = source(args.physical_root / f"trial-{trial}" / "session/session/requests/000001")
        b, sim = source(args.primary_arm / f"{condition}-01" / "decision-01")
        if not np.allclose(meta["K"], sim["K"], rtol=0, atol=1e-9):
            raise ValueError("different camera matrices")
        records.append(dict(condition=condition, physical=meta, simulation=sim))
        bar = np.full((32, 896, 3), 38, np.uint8)
        for x, text in ((8, f"{condition}   Go2   {trial}"), (456, f"{condition}   MuJoCo")):
            cv2.putText(
                bar, text, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (245, 245, 245), 1, cv2.LINE_AA
            )
        rows.append(np.vstack((bar, np.hstack((a, b)))))
    args.private_dest.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(args.private_dest / "camera-reference.jpg"), np.vstack(rows)):
        raise OSError("could not write private sheet")
    (args.private_dest / "sources.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
