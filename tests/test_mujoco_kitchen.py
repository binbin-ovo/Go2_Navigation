"""Kitchen camera, ray-based guards, scoring, motion response and offline episode wiring."""

from contextlib import closing
import json
import math
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
import pytest

from go2_perception.navigation import primitive
from go2_perception.vln.episode_mock import effective_mock_capability
from go2_perception.vln.episodes import file_sha256
from go2_perception.vln.kitchen_episode import (
    Archive,
    KitchenExecutor,
    SceneGuards,
    SimClock,
    response,
    scan_geometry,
)
from go2_perception.vln.kitchen_renderer import RenderProcess
from go2_perception.vln.kitchen_scene import CAMERA_X, CAMERA_Z, OBJECTS, kitchen_xml, score, starts
from go2_perception.vln.motion_profile import Hold
from go2_perception.vln.supervised import check_clearance

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "configs/go2_front_camera_calibration.yaml"


def test_declared_starts_and_scene():
    rows = starts()
    assert len(rows) == 80 and len({r["id"] for r in rows}) == 80
    assert rows == starts() and rows != starts(12)
    xml = ElementTree.fromstring(kitchen_xml())
    assert len(xml.findall(".//camera")) == 1
    camera = xml.find(".//camera")
    assert camera.get("xyaxes") == "0 -1 0 0 0 1"
    assert tuple(map(float, camera.get("pos").split())) == pytest.approx((CAMERA_X, 0, CAMERA_Z - 0.25))
    for r in rows:
        x, y, a = r["pose"]
        front, cy, *_ = OBJECTS[r["target"]]
        assert math.hypot(x - front, y - cy) == pytest.approx(r["range_m"])
        assert 2 <= r["range_m"] <= 3 and abs(y - cy) <= 0.30
        assert abs(a - math.atan2(cy - y, front - x)) <= math.radians(20)
        assert not score(r["pose"], r["target"])["success"]


@pytest.mark.parametrize(
    "requested,bounds",
    [(0.15, (0.11, 0.11)), (0.20, (0.21, 0.22)), (0.30, (0.43, 0.43)), (0.60, (0.70, 0.88))],
)
def test_response_and_drift(requested, bounds):
    for seed in range(12):
        measured, drift = response(
            {"type": "forward", "magnitude": requested}, np.random.default_rng(seed)
        )
        assert bounds[0] <= measured <= bounds[1] and 4 <= math.degrees(drift) <= 5
        for way, sign in (("left", 1), ("right", -1)):
            measured, sgn = response(
                dict(type="turn", direction=way, magnitude=math.radians(30)), np.random.default_rng(seed)
            )
            assert 26 <= math.degrees(measured) <= 34 and sgn == sign


def test_heading_head_distance_and_wrong_neighbor():
    p = [1.2, 0, 0]
    assert score(p, "dishwasher")["distance_m"] == pytest.approx(0.4)
    assert score(p, "dishwasher")["success"]
    assert score(p, "fridge")["wrong_object"] == "dishwasher"
    assert not score([1.6, 0, math.pi], "dishwasher")["success"]
    assert not score([1.099, 0, 0], "dishwasher")["success"]
    assert score([1.10, 0, 0], "dishwasher")["success"]


def floor_scan():
    x, y = np.meshgrid(np.arange(0.305, 3.05, 0.033), np.arange(-0.82, 0.83, 0.037))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -0.30)])


def test_scan_uses_production_guard_and_separates_noise_thresholds():
    pts = floor_scan()
    wall = np.array([[1.54, y, -0.13] for y in (-0.05, 0.03, 0.09)])
    clear, disc, detail = scan_geometry(np.vstack([pts, wall]))
    assert clear == pytest.approx(1.04) and detail["nearest_obstacle_m"] == 1.54
    assert disc["radius_m"] == 0.55 and disc["obstacle_returns"] == 0
    cap = effective_mock_capability(
        json.loads((ROOT / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())[
            "capability"
        ]
    )
    act = primitive(cap, "left", math.radians(30), "simulation")
    pose = dict(frame="sim", robot_epoch="E")
    for extra in (3, 5, 6, 7, 20, 21):
        _, disc, _ = scan_geometry(pts, extra)
        assert disc["obstacle_returns"] == extra
        geom = dict(
            pose, available=True, forward_clear_m=clear, directions=["forward"], observed_turn_disc=disc
        )
        for moving, allowed in ((False, 5), (True, 20)):
            if extra > allowed:
                with pytest.raises(Hold, match="observed_turn_disc"):
                    check_clearance(geom, pose, act, cap, moving=moving)
            else:
                check_clearance(geom, pose, act, cap, moving=moving)
    assert scan_geometry(np.empty((0, 3)))[:2] == (0.0, None)


class PoseOnly:
    def __init__(self, pose):
        self.pose = np.array(pose, dtype=float)

    def place(self, pose):
        self.pose[:] = pose


def test_history_only_contains_actual_interpolated_motion_and_settling():
    room = PoseOnly([0, 0, math.radians(175)])
    clock = SimClock(room)
    clock.advance(0.5, [1, 0, math.radians(-175)])
    clock.next_view()
    assert [r["observation_s"] for r in clock.history] == [100.0, 100.25, 100.5, 100.75]
    assert clock.history[1]["pose"] == pytest.approx([0.5, 0, math.pi])
    assert np.allclose(np.cos(clock.history[-2]["pose"][2]), np.cos(room.pose[2]))
    assert clock.history[-1]["pose"] == pytest.approx(room.pose)


def test_real_executor_dispatch_and_settling_keep_the_v2_contract():
    from test_five_move_navigation import grant_for, observation

    class Room(PoseOnly):
        def points(self):
            return floor_scan()

        def overlaps(self):
            return False

    room = Room([0, 0, 0])
    clock = SimClock(room)
    cap = effective_mock_capability(
        json.loads((ROOT / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())[
            "capability"
        ]
    )
    events = []
    ex = KitchenExecutor(
        cap, {"motion_seed": 7, "id": "E1"}, clock, SceneGuards(room, clock, 7, False), events.append
    )
    ex.arm(grant_for(ex))
    ex.observe(observation(ex, 1, angle=0))
    assert ex.state == "OBSERVING" and len(ex.attempts) == 1
    assert ex.attempts[0]["direction"] == "forward" and ex.attempts[0]["stop_verified"]
    result = next(e["result"] for e in events if e["type"] == "result")
    assert result["synthetic"] and result["stop_send_statuses"] == [0, 0, 0]
    assert result["motion_measurement"]["settled"] == pytest.approx(
        math.hypot(*room.pose[:2]), abs=0.002
    )
    assert 4 <= math.degrees(room.pose[2]) <= 5
    assert len(clock.history) >= 5


@pytest.mark.skipif(
    os.getenv("GO2_MUJOCO_TEST") != "1", reason="opt in to installed local MuJoCo offscreen renderer"
)
def test_real_kitchen_rays_camera_and_native_archive(tmp_path):
    work = Path(os.environ["GO2_WORKSPACE"])
    with closing(RenderProcess(work / "envs/model/bin/python", CAL)) as room:
        assert room.versions["mujoco"] == "3.3.7"
        for r in starts():
            room.place(r["pose"])
            assert not room.overlaps()
        # Independent reachability control from a centered start, using only scene geometry.
        for target, (front, cy, *_) in OBJECTS.items():
            for x in np.arange(front - 2.5, front - 0.79, 0.025):
                room.place([x, cy, 0])
                assert not room.overlaps()
            assert score(room.pose, target)["success"]
        room.place([-0.5, 0, 0])
        clock = SimClock(room)
        guards = SceneGuards(room, clock, 1, False)
        geo = guards.snapshot()["geometry"]
        assert geo["forward_clear_m"] == pytest.approx(2.0, abs=0.02)
        assert geo["observed_turn_disc"]["floor_returns"] >= 2
        for body_range in (2.95, 2.50, 1.50, 1.20, 1.00, 0.90, 0.80, 0.70):
            room.place([2 - body_range, 0, 0])
            assert guards.snapshot()["geometry"]["forward_clear_m"] == pytest.approx(
                body_range - 0.50, abs=0.02
            )
        room.place([1.8, 0, 0])
        assert room.overlaps()
        room.place([-0.5, 0, 0])
        raw = room.render()
        pre = room.prepare(raw, clock())
        assert raw.shape == pre.image.shape == (720, 1280, 3) and raw.dtype == np.uint8
        assert pre.metadata["source"]["rectified"] is False and pre.metadata["view"]["rectified"] is True

        # White refrigerator memo carries a red magnet left of the centered dishwasher.
        # A left yaw moves the same physical landmark to the right on the image.
        def red_x(image):
            r, g, b = image.astype(int).transpose(2, 0, 1)
            ys, xs = np.nonzero((r > g * 1.7) & (r > b * 1.7) & (r > 95) & (g < 100))
            assert len(xs) > 4
            return float(np.median(xs))

        before = red_x(pre.image)
        room.place([-0.5, 0, 0.1])
        after = red_x(room.prepare(room.render(), clock()).image)
        assert before < pre.metadata["view"]["K"][0][2] and after > before + 30
        room.place([-0.5, 0, 0])
        store = Archive(tmp_path, room)
        clock.advance(2)
        grant = dict(instruction="Go to the dishwasher and stop.", clock_epoch="kitchen_sim")
        req = store.request({"id": "fixture"}, grant, clock, 1)
        assert len(req.job["frames"]) == 8 and len(store.images) == 1
        assert set(req.job) == {
            "instruction",
            "episode_id",
            "decision_id",
            "clock_epoch",
            "decision_time_s",
            "frames",
        }
        assert all(
            set(f) == {"path", "sha256", "observation_s", "available_s"} for f in req.job["frames"]
        )
        assert all(file_sha256(f["path"]) == f["sha256"] for f in req.job["frames"])
        assert req.context["current_source"]["exposure_monotonic_s"] == clock()
        assert req.context["history"][-1]["rectification"]["source"]["stamp_host"]["t"] == clock()
        assert not any(m.startswith("unitree_sdk") for m in sys.modules)


def test_archive_reaudit_rejects_replaced_native_view(tmp_path):
    from evaluate_mujoco_kitchen import verify_archives
    from go2_perception.vln.bounded_context import select_context

    def save(path, data):
        path.write_text(json.dumps(data))

    case = starts(per_target=1)[0]
    root = tmp_path / case["id"]
    req = root / "decision-01"
    (req / "native").mkdir(parents=True)
    (tmp_path / "worker").mkdir()
    save(tmp_path / "worker/model.json", {"checkpoint": "C", "upstream_code": "S"})
    save(root / "model_session.json", {"worker": "worker"})
    frame = req / "frame_0000.png"
    native = req / "native/input_0000.png"
    raw = root / "raw.png"
    for path in (frame, native, raw):
        path.write_bytes(b"archive check fixture")
    h = file_sha256(native)
    grid = [dict(observation_s=100.0, available_s=100.0, pose=case["pose"])]
    plan = select_context(grid, 100.0)
    src = dict(observation_s=100.0, raw_path=raw.name, raw_sha256=h)
    ident = dict(clock_epoch="E1", decision_id="P001", episode_id=case["id"])
    job = dict(
        ident,
        decision_time_s=100.0,
        instruction="test",
        frames=[dict(observation_s=100.0, available_s=100.0, path=str(frame), sha256=h)],
    )
    data = dict(
        ident,
        native_output="fixture",
        waypoints=[[0, 0, 0]] * 10,
        decoder_stop=True,
        status="decoded",
        native_selected_frame_indices=[0],
    )
    pred = dict(
        backend="lightnav",
        mock=False,
        source_frame=src,
        instruction="test",
        native_output="fixture",
        waypoints=data["waypoints"],
        native_stop=True,
        source_image=dict(path=str(native.relative_to(root)), file_sha256=h),
    )
    save(req / "job.json", job)
    save(
        req / "snapshot.json", dict(bounded_context=plan, history=[{"source": src}], current_source=src)
    )
    save(req / "native/result.json", data)
    save(
        root / "episode.json",
        dict(
            case=case,
            evaluation=score(case["pose"], case["target"]),
            final_pose=case["pose"],
            camera_grid=grid,
            grant={"instruction": "test"},
            decisions=[dict(request=req.name, sim_s=100.0, prediction=pred)],
        ),
    )
    spec = dict(
        cases=[case],
        checkpoint="C",
        upstream="S",
        implementation_sha256={},
        calibration_sha256=file_sha256(CAL),
    )
    assert verify_archives(tmp_path, spec)["native_decisions"] == 1
    native.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="archived image changed"):
        verify_archives(tmp_path, spec)


def test_evaluator_only_native_mark_hits_known_visible_meshes():
    pytest.importorskip("mujoco", reason="ray attribution requires the optional MuJoCo environment")
    from inspect_mujoco_grounding import hit, Kitchen

    view = dict(
        rectified=True,
        size_wh=[1280, 720],
        distortion_model="pinhole_radtan",
        crop_xywh=[0, 0, 1280, 720],
        padding_ltrb=[0] * 4,
        K=[[800, 0, 639.5], [0, 800, 359.5], [0, 0, 1]],
    )
    with closing(Kitchen(CAL)) as room:
        pose = [-0.5, 0, 0]
        for point, label in (
            ([0.5, 0.5], "dishwasher"),
            ([0.27, 0.5], "fridge"),
            ([0.72, 0.5], "stove"),
            ([0.5, 0.95], "background"),
        ):
            assert hit(room, pose, view, point)["label"] == label
        assert hit(room, pose, view, None) is None
        with pytest.raises(ValueError, match="unsupported view"):
            hit(room, pose, dict(view, crop_xywh=[2, 1, 640, 480]), [0.5, 0.5])
