"""Run a predeclared kitchen arm with the genuine policy from the specified Git checkout."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic

BENCH = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="fresh basename in GO2_WORKSPACE/runs/mujoco_parity")
    p.add_argument("--bench-commit", required=True, help="full frozen bench commit")
    p.add_argument("--legacy-root", type=Path, help="detached checkout at the historical policy commit")
    p.add_argument(
        "--arm",
        default="primary",
        choices=("primary", "legacy10", "current10", "ideal", "original", "flat"),
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="separate unscored technical smoke test")
    args = p.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        p.error("invalid run name")
    if any(os.environ.get(k) != "0" for k in ("GO2_HARDWARE", "GO2_SUPERVISED_LIVE")):
        p.error("both physical opt-ins must explicitly be zero")
    if args.arm == "legacy10" and not args.legacy_root:
        p.error("legacy arm requires the detached source checkout")
    policy = args.legacy_root.resolve() if args.arm == "legacy10" else BENCH
    paths = list(
        dict.fromkeys(
            str(i) for i in (policy / "src", policy / "hardware", policy / "scripts", BENCH / "src")
        )
    )
    sys.path[:0] = paths
    os.environ.update(
        PYTHONPATH=os.pathsep.join(paths),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import cv2
    from go2_mujoco import design
    from go2_mujoco.episode import run_episode, wait_for_worker
    from go2_mujoco.renderer import RenderProcess
    from go2_mujoco.scene import kitchen_xml
    from go2_perception.vln.episodes import file_sha256
    from go2_perception.vln.shadow import write_json
    from go2_perception.vln.shadow_worker import ProcessWorker

    workspace = Path(os.environ["GO2_WORKSPACE"]).resolve()
    src = design.parity(
        policy, design.LEGACY if args.arm == "legacy10" else design.CURRENT, args.bench_commit
    )
    assets = workspace / "weights/lightnav"
    calibration = policy / "configs/go2_front_camera_calibration.yaml"
    cases = design.matrix(args.arm, smoke=args.smoke)
    appearance = cases[0]["appearance"]
    summary = dict(
        schema="go2-mujoco-parity-v2",
        arm=args.arm,
        cases=cases,
        smoke=args.smoke,
        source=src,
        checkpoint=design.CHECKPOINT,
        upstream=design.UPSTREAM,
        calibration_sha256=file_sha256(calibration),
        scene_sha256=design.sha(kitchen_xml(appearance).encode()),
        model_manifests={
            name: file_sha256(assets / name)
            for name in ("source_local_v2_identity.json", "checkpoint_identity.json")
        },
        episode_parameters=json.loads((BENCH / "configs/mujoco_episode_parameters.json").read_text()),
        grant=dict(deadline_s=360, radius_m=3, alignment_deg=12, autonomous=True),
        virtual_inference_s=1.75,
        seed=20261205,
    )
    summary = json.loads(json.dumps(summary))
    out = workspace / "runs/mujoco_parity" / args.run / (args.arm + ("-smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=args.resume)
    manifest = out / "manifest.json"
    if args.resume and manifest.exists():
        if json.loads(manifest.read_bytes()) != summary:
            raise ValueError("resume would change the experiment")
    else:
        write_json(manifest, summary)
    pending = [c for c in cases if not (out / c["id"] / "episode.json").exists()]
    if not pending:
        return
    session = Path(tempfile.mkdtemp(prefix="invocation-", dir=out)) / "worker"
    model = workspace / "envs/model/bin/python"
    fixture = json.loads((policy / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())
    cv2.setNumThreads(1)
    with (
        closing(RenderProcess(model, calibration, appearance)) as room,
        closing(
            ProcessWorker(
                python=model,
                assets=assets,
                config=policy / "configs/pretrained_vln.yaml",
                device="mps",
                output=session,
                preparation_mode="cached",
                tensor_evidence="skip",
                episode_context=True,
            )
        ) as worker,
    ):
        wait_for_worker(worker, startup=True)
        identity = json.loads((session / "model.json").read_bytes())
        design.model_identity(identity)
        if room.versions["mujoco"] != "3.3.7":
            raise ValueError("unexpected MuJoCo version")
        write_json(
            session / "bench_runtime.json",
            dict(
                renderer=room.versions,
                core_python=sys.version,
                core_numpy=__import__("numpy").__version__,
                core_opencv=cv2.__version__,
            ),
        )
        for c in pending:
            if shutil.disk_usage(out).free < 2 * 1024**3:
                raise OSError("less than 2 GiB free for private archives")
            os.environ["GO2_SEARCH_SIDE"] = c["search_side"]
            folder = out / c["id"]
            if folder.exists():
                folder.rename(
                    Path(tempfile.mkdtemp(prefix=c["id"] + ".interrupted-", dir=out)) / "archive"
                )
            folder.mkdir()
            write_json(folder / "model_session.json", dict(worker=str(session.relative_to(out))))
            print(f"Start {args.arm} {c['id']}", flush=True)
            start = monotonic()
            e = run_episode(c, room, folder, worker, fixture)
            print(
                f"{args.arm} {c['id']} {e['result']['outcome']} strict={e['evaluation']['success']} "
                f"moves={e['result']['moves']} {monotonic() - start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
