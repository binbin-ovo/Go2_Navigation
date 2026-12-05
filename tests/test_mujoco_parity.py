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
from go2_mujoco.episode import (
    Archive,
    KitchenExecutor,
    SceneGuards,
    SimClock,
    response,
    scan_geometry,
)
from go2_mujoco.renderer import RenderProcess
from go2_mujoco.scene import CAMERA_X, CAMERA_Z, OBJECTS, kitchen_xml, score
from go2_mujoco.design import matrix, arrival
from go2_perception.vln.motion_profile import DISC_RADIUS_M
from go2_perception.vln.motion_profile import Hold
from go2_perception.vln.supervised import check_clearance

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "configs/go2_front_camera_calibration.yaml"


def test_declared_starts_and_scene():
    rows = matrix("primary")
    assert len(rows) == 60 and len({r["id"] for r in rows}) == 60
    assert rows == matrix("primary") and rows != matrix("primary", 12)
    assert [r["pose"] for r in matrix("current10")] == [r["pose"] for r in matrix("legacy10")]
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
        offset = {"A": 0, "B": -60, "C": 180}[r["condition"]]
        assert abs(
            math.remainder(a - math.atan2(cy - y, front - x) - math.radians(offset), 2 * math.pi)
        ) <= math.radians(5)
        assert not score(r["pose"], r["target"])["success"]


@pytest.mark.parametrize(
    "requested,bounds",
    [(0.15, (0.08, 0.16)), (0.23, (0.12, 0.23)), (0.60, (0.45, 0.89))],
)
def test_response_and_drift(requested, bounds):
    for seed in range(12):
        measured, drift, lateral = response(
            {"type": "forward", "magnitude": requested}, np.random.default_rng(seed)
        )
        assert (
            bounds[0] <= measured <= bounds[1]
            and 2 <= math.degrees(drift) * 0.60 / requested <= 6
            and lateral == 0
        )
        for way, sign in (("left", 1), ("right", -1)):
            measured, sgn, sideways = response(
                dict(type="turn", direction=way, magnitude=math.radians(30)), np.random.default_rng(seed)
            )
            assert 26 <= math.degrees(measured) <= 34 and sgn == sign and abs(sideways) <= 0.12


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
    assert disc["radius_m"] == DISC_RADIUS_M and disc["obstacle_returns"] == 0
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

        def clearance(self):
            return 0.16

    room = Room([0, 0, 0])
    clock = SimClock(room)
    cap = effective_mock_capability(
        json.loads((ROOT / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())[
            "capability"
        ]
    )
    events = []
    ex = KitchenExecutor(
        cap,
        {"motion_seed": 7, "id": "E1", "motion": "observed"},
        clock,
        SceneGuards(room, clock, 7, False),
        events.append,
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
    assert 0 < math.degrees(room.pose[2]) <= 6
    assert clock() >= ex.grant["issued"] + 4.0
    assert len(clock.history) >= 17


@pytest.mark.skipif(
    os.getenv("GO2_MUJOCO_TEST") != "1", reason="opt in to installed local MuJoCo offscreen renderer"
)
def test_real_kitchen_rays_camera_and_native_archive(tmp_path):
    work = Path(os.environ["GO2_WORKSPACE"])
    with closing(RenderProcess(work / "envs/model/bin/python", CAL)) as room:
        assert room.versions["mujoco"] == "3.3.7"
        for r in matrix("primary"):
            room.place(r["pose"])
            assert not room.overlaps()
        # Independent reachability control from a centered start, using only scene geometry.
        for x in np.linspace(-0.5, 1.2, 45):
            room.place([x, 0, 0])
            assert not room.overlaps()
        assert score(room.pose, "dishwasher")["success"]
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

        # Positive body yaw moves a previously central vertical edge to the right.
        room.place([-0.5, 0, 0.10])
        next_view = room.prepare(room.render(), clock()).image
        import cv2

        before_gray = cv2.cvtColor(pre.image, cv2.COLOR_RGB2GRAY)
        after_gray = cv2.cvtColor(next_view, cv2.COLOR_RGB2GRAY)
        corr = cv2.matchTemplate(
            after_gray[240:470], before_gray[270:425, 475:735], cv2.TM_CCOEFF_NORMED
        )
        assert cv2.minMaxLoc(corr)[3][0] > 475 + 30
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
    from go2_mujoco.archive import verify_archives
    from go2_perception.vln.bounded_context import select_context

    def save(path, data):
        path.write_text(json.dumps(data))

    case = matrix("primary")[0]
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


def test_approximate_arrival_does_not_credit_fridge_or_facing_away():
    assert arrival([0.99, 0, 0], "dishwasher")[0]
    assert not score([0.99, 0, 0], "dishwasher")["success"]
    assert not arrival([1.30, 0.70, 0], "dishwasher")[0]
    assert not arrival([1.45, 0, math.pi], "dishwasher")[0]


def test_partial_scan_is_causal_and_does_not_create_coverage():
    from go2_mujoco.episode import partial_scan

    pts = floor_scan()
    a = partial_scan(pts, np.random.default_rng(2))
    assert 0 < len(a) < len(pts)
    assert np.array_equal(a, partial_scan(pts, np.random.default_rng(2)))
    assert partial_scan(pts[:0], np.random.default_rng(2)).shape == (0, 3)
    clock = SimClock(PoseOnly([0, 0, 0]))
    clock.advance(1, [1, 0, 0])
    assert clock.pose_at(100.5) == pytest.approx([0.5, 0, 0])


def test_parity_refuses_wrong_revision_and_untracked_source(monkeypatch):
    from go2_mujoco import design

    with pytest.raises(ValueError, match="undeclared"):
        design.parity(ROOT, "0" * 40, "0" * 40)

    def files(root, *args):
        if args[0] == "rev-parse":
            return design.CURRENT.encode()
        if args[0] == "status":
            return b"?? altered_source.py"
        raise AssertionError(args)

    monkeypatch.setattr(design, "git", files)
    with pytest.raises(ValueError, match="dirty tree"):
        design.parity(ROOT, design.CURRENT, design.CURRENT)


def test_projected_search_side_and_paired_environment():
    new, old = matrix("current10"), matrix("legacy10")
    assert new == old and all(c["max_moves"] == 10 for c in old)
    assert {c["search_side"] for c in new if c["condition"] == "C"} == {"right"}
    for arm, key in (("ideal", "lidar"), ("flat", "appearance"), ("original", "motion")):
        for base, c in zip(matrix("primary"), matrix(arm)):
            assert [k for k in c if base[k] != c[k]] == [key]


def test_parity_refuses_imports_from_another_checkout(tmp_path, monkeypatch):
    from go2_mujoco import design

    def archived(root, *args):
        if args[0] == "rev-parse":
            return design.CURRENT.encode()
        if args[0] in ("status", "merge-base", "diff"):
            return b""
        raise AssertionError(args)

    monkeypatch.setattr(design, "git", archived)
    with pytest.raises(ValueError, match="wrong imported go2_perception.navigation"):
        design.parity(tmp_path, design.CURRENT, design.CURRENT)


@pytest.mark.parametrize("clearance,expect_contact", [(0.09, False), (-0.002, True)])
def test_approved_turn_proximity_and_attempted_contact_are_distinct(
    monkeypatch, clearance, expect_contact
):
    class Room(PoseOnly):
        def points(self):
            return floor_scan()

        def clearance(self):
            return clearance

    room = Room([0, 0, 0])
    clock = SimClock(room)
    guards = SceneGuards(room, clock, 19, False)
    cap = effective_mock_capability(
        json.loads((ROOT / "examples/supervised_navigation/synthetic_cycle.json").read_bytes())[
            "capability"
        ]
    )
    ex = KitchenExecutor(
        cap, dict(id="E", motion_seed=19, motion="observed"), clock, guards, lambda e: None
    )
    action = primitive(cap, "right", math.radians(30), "simulation")
    monkeypatch.setattr("go2_mujoco.episode.response", lambda *args: (math.radians(30), -1, 0.12))
    result = ex._fake_motion(
        action, dict(events=[], stop_send_statuses=[]), area_guard=lambda s, p: None
    )
    measured = result["events"][-1]
    assert measured["nominal_guard_pass_ticks"] > 0
    assert measured["nominal_turn_cleared_but_drift_risk"]
    assert measured["swept_collision_rejected"] is expect_contact
    if expect_contact:
        assert result["reason"] == "simulation_swept_proxy_obstructed"
        assert room.pose == pytest.approx([0, 0, 0])
    else:
        assert result["motion_measurement"]["termination"] == "settled_turn_outside_translation_budget"
        assert room.pose[:2] == pytest.approx([0, 0.12], abs=1e-8)


def test_original_motion_ablation_keeps_december_four_response():
    for request, value in ((0.15, 0.11), (0.30, 0.43)):
        travel, yaw, lateral = response(
            {"type": "forward", "magnitude": request}, np.random.default_rng(9), "original"
        )
        assert travel == pytest.approx(value) and 4 <= math.degrees(yaw) <= 5 and lateral == 0
