"""Simulation-only sensor, motion and archive adapters for the unchanged five-move application."""

from copy import deepcopy
import math
import os
from time import monotonic, sleep
from types import SimpleNamespace

import cv2
import numpy as np

from go2_perception.vln.bounded_context import select_context, validate_context
from go2_perception.vln.episode_app import EpisodeUI
from go2_perception.vln.episode_mock import effective_mock_capability
from go2_perception.vln.episodes import file_sha256
from go2_perception.vln.five_move import EpisodeExecutor, SCHEMA
from go2_perception.vln.interactive_app import prediction_source_image
from .scene import score
from go2_perception import navigation
from go2_perception.vln import five_move
from pathlib import Path
import json
from bisect import bisect_right
from unittest.mock import patch
from go2_perception.vln.motion_profile import Hold, measure_outcome, wrap
from go2_perception.vln.shadow import write_json
from go2_perception.vln.shadow_display import target_fraction
from go2_perception.vln.supervised import MODEL_REVISION, current_checks, digest
from go2_perception.vln.supervised_executor import FakeGuards


def legacy_response(action, rng):
    """One draw per requested step. Endpoints are observations; interpolation is a bench assumption."""
    request = action["magnitude"]
    if action["type"] == "forward":
        if not 0 < request <= 0.60 + 1e-9:
            raise ValueError("forward response outside specified domain")
        distance = np.interp(request, [0, 0.15, 0.30, 0.60], [0, 0.11, 0.43, rng.uniform(0.70, 0.88)])
        return float(distance), math.radians(rng.uniform(4, 5))
    sign = 1 if action["direction"] == "left" else -1
    return request * rng.uniform(26 / 30, 34 / 30), sign


def response(action, rng, condition="observed"):
    if condition == "original":
        distance, drift = legacy_response(action, rng)
        return distance, drift, 0.0
    requested = action["magnitude"]
    if action["type"] == "forward":
        if not 0 < requested <= 0.60 + 1e-9:
            raise ValueError("unsupported forward request")
        knots = [0, 0.15, 0.23, 0.60]
        low = np.interp(requested, knots, [0, 0.08, 0.12, 0.45])
        high = np.interp(requested, knots, [0, 0.16, 0.23, 0.89])
        return rng.uniform(low, high), math.radians(rng.uniform(2, 6)) * requested / 0.60, 0.0
    length, sign = legacy_response(action, rng)
    limit = 0.12 if sign < 0 else 0.07
    return length, sign, rng.uniform(-limit, limit) * requested / math.radians(30)


def partial_scan(points, rng):
    angles = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    center = rng.uniform(-150, 150)
    keep = (np.abs(angles - center) > 8) & (rng.random(len(points)) > 0.22)
    if rng.random() < 0.25:
        keep &= ~((np.abs(angles) < 12) & (points[:, 2] > -0.2) & (rng.random(len(points)) < 0.87))
    selected = points[keep].copy()
    selected += rng.normal(0, 0.004, selected.shape)
    return selected


def scan_geometry(points, extra_returns=0):
    # This module's numerical functions have no DDS imports at module load.
    from supervised_guards import forward_clearance, turn_disc

    clear, detail = forward_clearance(points)
    disc = None
    if "ground_coef" in detail:
        coef = detail["ground_coef"]
        if extra_returns:
            # Isolated small cluster on one swept side, outside the forward corridor.
            angles = np.deg2rad(np.linspace(57, 59, extra_returns))
            xy = np.column_stack([0.32 * np.cos(angles), 0.32 * np.sin(angles)])
            noisy = np.column_stack([xy, coef[0] + xy @ np.asarray(coef[1:]) + 0.17])
            points = np.vstack([points, noisy])
        disc, detail["turn_disc"] = turn_disc(points, coef)
    return clear, disc, detail


class SceneGuards(FakeGuards):
    def __init__(self, room, clock, seed, noise):
        super().__init__(clock)
        self.room, self.seed, self.noise = room, seed, noise
        self.cached = None

    def snapshot(self, observed_s=None):
        snap = super().snapshot(observed_s)
        self.x, self.y, self.yaw = map(float, self.room.pose)
        snap["pose"].update(x_m=self.x, y_m=self.y, yaw_rad=self.yaw)
        now = self.clock()
        tick = math.floor((now - 0.05 + 1e-8) * 10) if self.noise else 0
        scanned = tick / 10 if self.noise else now
        pose = self.room.pose.copy()
        then = self.clock.pose_at(scanned) if self.noise else pose
        key = (tuple(pose), tick)
        if not self.cached or self.cached[0] != key:
            rng = np.random.default_rng([self.seed, tick])
            self.room.place(then)
            try:
                points = self.room.points()
            finally:
                self.room.place(pose)
            count = len(points)
            extra = 0
            if self.noise:
                from supervised_guards import to_current_base

                points = to_current_base(partial_scan(points, rng), then, pose)
                extra = int(rng.integers(3, 8)) if rng.random() < 0.15 else 0
            clear, disc, detail = scan_geometry(points, extra)
            self.cached = (
                key,
                clear,
                disc,
                {
                    **detail,
                    "added_returns": extra,
                    "ray_hits": count,
                    "retained_points": len(points),
                    "sensor_condition": "partial" if self.noise else "ideal",
                },
            )
        _, clear, disc, self.detail = self.cached
        geo = snap["geometry"]
        geo["monotonic_s"] = scanned
        geo.update(
            available=clear > 0,
            directions=["forward"] if clear > 0 else [],
            forward_clear_m=round(clear, 4),
            turn_clear_rad=0.0,
            source="MuJoCo ray-cast cloud",
        )
        if disc is not None:
            geo["observed_turn_disc"] = disc
        snap["capture_uncertainty_bound_s"] = 0.0  # exact simulation clock
        return snap


class SimClock:
    """Advance only simulated time. Sample actual proxy poses on a causal 4 Hz grid."""

    def __init__(self, room):
        self.room, self.now, self.next = room, 100.0, 100.0
        self.history = []
        self.knots = [(self.now, room.pose.copy())]
        self.knot_times = [self.now]
        self.advance(0)

    def __call__(self):
        return self.now

    def advance(self, duration, destination=None):
        old = self.room.pose.copy()
        delta = np.zeros(3) if destination is None else np.asarray(destination) - old
        delta[2] = wrap(delta[2])
        end = self.now + duration
        while self.next <= end + 1e-10:
            frac = np.clip((self.next - self.now) / duration, 0, 1) if duration else 0.0
            pose = old + frac * delta
            self.history.append(dict(observation_s=self.next, available_s=self.next, pose=pose.tolist()))
            self.next += 0.25
        if destination is not None:
            self.room.place(destination)
        self.now = end
        if end > self.knot_times[-1]:
            self.knots.append((end, self.room.pose.copy()))
            self.knot_times.append(end)

    def pose_at(self, stamp):
        j = bisect_right(self.knot_times, stamp)
        if j == 0 or j == len(self.knots):
            return self.knots[0 if j == 0 else -1][1].copy()
        t, a = self.knots[j - 1]
        u, b = self.knots[j]
        delta = b - a
        delta[2] = wrap(delta[2])
        return a + delta * ((stamp - t) / (u - t))

    def next_view(self):
        self.advance(self.next - self.now)


class KitchenExecutor(EpisodeExecutor):
    """Only the offline actuator is specialized; authorize/observe/track/select/dispatch stay native."""

    def __init__(self, cap, case, clock, guards, emit):
        self.sim, self.case = clock, case
        super().__init__(
            cap,
            case["id"],
            guards=guards,
            monotonic=clock,
            sleep=clock.advance,
            wall=lambda: 1.0,
            emit=emit,
            live=False,
        )

    def _fake_motion(self, action, result, *, area_guard):
        clock, room = self.sim, self.sim.room
        rng = np.random.default_rng([self.case["motion_seed"], len(self.attempts)])
        target, drift, lateral = response(action, rng, self.case["motion"])
        start = room.pose.copy()
        min_clearance, nominal_ticks, contact = None, 0, False
        progress = 0.0
        result["started_monotonic_s"] = clock()
        termination, reason = "synthetic_feedback_trigger", "kinematic_step_settled"
        while progress < target - 1e-9:
            snap = self.guards.snapshot()
            try:
                current_checks(
                    snap,
                    action,
                    self.cap,
                    clock(),
                    capture=False,
                    progress=progress,
                    moving=progress > 0,
                )
                area_guard(snap, progress)
                nominal_ticks += 1
                increment = min(target - progress, action["speed"] * 0.05)
                pose = room.pose.copy()
                if action["type"] == "forward":
                    dyaw = drift * increment / target
                    pose[:2] += increment * np.array(
                        [math.cos(pose[2] + dyaw / 2), math.sin(pose[2] + dyaw / 2)]
                    )
                    pose[2] = wrap(pose[2] + dyaw)
                else:
                    pose[2] = wrap(pose[2] + drift * increment)
                    pose[:2] += (
                        lateral
                        * (increment / target)
                        * np.array([-math.sin(start[2]), math.cos(start[2])])
                    )
                old = room.pose.copy()
                delta = pose - old
                delta[2] = wrap(delta[2])
                divisions = max(
                    1,
                    math.ceil(np.linalg.norm(delta[:2]) / 0.015),
                    math.ceil(abs(delta[2]) / math.radians(2)),
                )
                try:
                    for fraction in np.linspace(0, 1, divisions + 1):
                        room.place(old + fraction * delta)
                        space = room.clearance()
                        min_clearance = space if min_clearance is None else min(min_clearance, space)
                        if space < 0:
                            contact = True
                            raise Hold("simulation_swept_proxy_obstructed")
                finally:
                    room.place(old)
            except Hold as exc:
                termination, reason = "constraint_rejection", str(exc)
                result["events"].append(
                    dict(
                        synthetic=True,
                        reason=reason,
                        guard=snap,
                        detail=self.guards.detail,
                        progress=progress,
                    )
                )
                break
            clock.advance(increment / action["speed"], pose)
            progress += increment
        # The v2 synthetic-result contract models three zero updates and release. Each
        # zero holds the simulated pose; no command client or RPC exists in this process.
        stopped_pose = room.pose.copy()
        for _ in range(3):
            clock.advance(self.cap["limits"]["stationary_dwell_s"] / 3)
            if not np.array_equal(stopped_pose, room.pose):
                raise RuntimeError("simulation moved while settling")
            result["stop_send_statuses"].append(0)
        result["release_rpc_code"] = 0
        # A stationary proxy satisfies the live monitor's 3.0 s elapsed / 2.5 s still
        # condition at its earliest possible release check. All frames stay on the causal grid.
        clock.advance(3.0)
        if (
            action["type"] == "turn"
            and math.dist(start[:2], room.pose[:2]) > action["segment"]["translation_budget_m"]
        ):
            termination = "settled_turn_outside_translation_budget"
            if reason == "kinematic_step_settled":
                reason = termination
        measured = measure_outcome(
            action, progress, progress, progress, termination=termination, stop_verified=True
        )
        within_tolerance = (
            measured["outcome"] == "target_within_tolerance" and not measured["interrupted_or_blocked"]
        )
        result.update(
            status="completed" if within_tolerance else "ended",
            reason=reason,
            measured_progress=progress,
            observed_stationary=True,
            motion_measurement=measured,
            ownership_released=True,
            post_release_stationary=True,
        )
        result["events"].append(
            dict(
                synthetic=True,
                sampled_response=target,
                lateral_response_m=lateral,
                nominal_guard_pass_ticks=nominal_ticks,
                minimum_swept_surface_gap_m=min_clearance,
                swept_collision_rejected=contact,
                nominal_turn_cleared_but_drift_risk=bool(
                    action["type"] == "turn"
                    and nominal_ticks
                    and min_clearance is not None
                    and min_clearance <= 0.12 + 0.45 * math.radians(1)
                ),
                drift_or_turn_sign=drift,
                pose=room.pose.tolist(),
            )
        )
        return result


def wait_for_worker(worker, startup=False):
    deadline = monotonic() + (180 if startup else 60)
    while monotonic() < deadline:
        message = worker.poll(monotonic())
        if (startup and worker.ready) or message is not None:
            return message
        sleep(0.01)
    raise TimeoutError("offline model worker time limit")


class Archive:
    def __init__(self, root, room):
        self.root, self.room = root, room
        (root / "views").mkdir(parents=True)
        self.images = {}
        self.events = []

    def event(self, kind, stamp, **fields):
        self.events.append(dict(type=kind, sim_s=stamp, **fields))

    def view(self, row):
        key = tuple(row["pose"])
        stamp = row["observation_s"]
        if key not in self.images:
            self.room.place(key)
            raw = self.room.render()
            view = self.room.prepare(raw, stamp)
            stem = f"view_{len(self.images):04}"

            def save(suffix, image):
                path = self.root / "views" / (stem + suffix + ".png")
                if not cv2.imwrite(
                    str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]
                ):
                    raise OSError(f"image write failed: {path}")
                return path, file_sha256(path)

            rawpath, rawhash = save("_raw", raw)
            path, h = save("_rectified", view.image)
            self.images[key] = path, h, view.metadata, rawpath, rawhash
        path, h, metadata, rawpath, rawhash = self.images[key]
        metadata = deepcopy(metadata)
        metadata["source"]["stamp_host"]["t"] = stamp
        src = dict(
            frame_id=f"F{round(stamp * 4):06}",
            clock_epoch="kitchen_sim",
            observation_s=stamp,
            available_s=stamp,
            received_monotonic_s=stamp,
            exposure_monotonic_s=stamp,
            raw_path=str(rawpath.relative_to(self.root)),
            raw_sha256=rawhash,
        )
        return path, h, dict(source=src, rectification=metadata)

    def request(self, case, grant, clock, seq):
        rows = clock.history
        cutoff = rows[-1]["observation_s"]
        plan = select_context(rows, cutoff)
        root = self.root / f"decision-{seq:02d}"
        root.mkdir()
        frames, history = [], []
        pose = self.room.pose.copy()
        try:
            for j, index in enumerate(plan["source_indices"]):
                row = rows[index]
                path, h, item = self.view(row)
                dest = root / f"frame_{j:04d}.png"
                os.link(path, dest)
                frames.append(
                    dict(
                        path=str(dest),
                        sha256=h,
                        observation_s=row["observation_s"],
                        available_s=row["available_s"],
                    )
                )
                history.append(item)
        finally:
            self.room.place(pose)
        ident = dict(
            session_id=case["id"], source_id="mujoco_rgb", clock_epoch=grant["clock_epoch"], sequence=seq
        )
        job = dict(
            episode_id=case["id"],
            decision_id=f"P{seq:03d}",
            clock_epoch=grant["clock_epoch"],
            decision_time_s=cutoff,
            instruction=grant["instruction"],
            frames=frames,
        )
        validate_context(plan, job)
        ctx = dict(
            identity=ident,
            bounded_context=plan,
            source_cutoff_s=cutoff,
            current_source=history[-1]["source"],
            history=history,
        )
        write_json(root / "snapshot.json", ctx)
        write_json(root / "job.json", job)
        return SimpleNamespace(folder=root, context=ctx, job=job)


class SimulationUI(EpisodeUI):
    """Bind a genuine checkpoint to a synthetic observation; keep live review/grounding unchanged."""

    def proposal(self, pred):
        proposal, path = super().proposal(pred)
        proposal.update(
            synthetic=True,
            model_identity=dict(
                checkpoint="LightOriginsHQ/LightNav-0",
                revision=MODEL_REVISION,
                processor_revision=MODEL_REVISION,
            ),
        )
        return proposal, path


class EpisodePort:
    def __init__(self, executor, clock):
        self.ex, self.clock = executor, clock

    def send(self, msg):
        if msg["type"] == "episode_observe":
            self.ex.observe(msg)
        elif msg["type"] == "episode_identified":
            self.ex.review(msg)
        else:
            raise ValueError("unsupported simulation event")

    def guard_at(self, stamp, tolerance):
        if abs(stamp - self.capture_stamp) > 1e-8:
            raise ValueError("sensor and simulated camera capture differ")
        return self.capture_guard


def run_episode(case, room, root, worker, fixture):
    wall = monotonic()
    room.place(case["pose"])
    if room.overlaps():
        raise ValueError("initial proxy overlaps scene")
    clock = SimClock(room)
    # Only the isolated process receives virtual monotonic time for the recent-clearance window.
    with patch.object(five_move, "time", SimpleNamespace(monotonic=clock), create=True):
        return _episode(case, room, root, worker, fixture, clock, wall)


def _episode(case, room, root, worker, fixture, clock, wall):
    store = Archive(root, room)
    cap = effective_mock_capability(deepcopy(fixture["capability"]))
    settings = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/mujoco_episode_parameters.json").read_text()
    )
    cap.update(settings)
    guards = SceneGuards(room, clock, case["motion_seed"], case["lidar"] == "partial")
    ex = KitchenExecutor(cap, case, clock, guards, store.events.append)
    grant = dict(
        schema=SCHEMA,
        episode_id=case["id"],
        capability_sha256=digest(cap),
        operator="sim_autonomous",
        target=case["target"],
        instruction=navigation.expand_target(case["target"])["instruction"],
        trial_id=case["id"],
        session_id=case["id"],
        instruction_id="I1",
        clock_epoch="kitchen_sim",
        origin=guards.snapshot()["pose"],
        max_moves=case["max_moves"],
        issued=clock(),
        deadline=clock() + navigation.MAX_EPISODE_SECONDS,
        area_radius_m=3.0,
        alignment_deg=12.0,
        area_inspected=True,
        exclusive_and_intervention_confirmed=True,
    )
    ex.arm(grant)
    app = SimpleNamespace(
        store=store,
        monotonic=clock,
        predictions={},
        session=SimpleNamespace(session_id=case["id"], replay_anchor=(0.0, 0.0, 1.0)),
    )
    app.prediction_image_path = lambda pid: root / app.predictions[pid]["source_image"]["path"]
    port = EpisodePort(ex, clock)
    ui = SimulationUI(
        app,
        cap,
        port,
        False,
        case["id"],
        {"max_moves": case["max_moves"], "autonomous": True},
        {"target": case["target"]},
    )
    ui.grant, ui.instruction_id = grant, "I1"
    clock.advance(0.75)
    rows = []
    # The production standing-clearance sampler gates collection on a live sensor. Give only this
    # reader that interface. It has no command method. The executor stays synthetic throughout.
    idle_sensor = SimpleNamespace(
        live=True, guards=guards, grant=grant, outcome=None, clearances=getattr(ex, "clearances", None)
    )
    while not ex.outcome:
        clock.advance(0.2)  # wait for a scan acquired after the most recent settle
        clock.next_view()
        ex.tick()
        if ex.outcome:
            break
        seq = len(rows) + 1
        if seq > 65:
            raise RuntimeError("executor decision limit exceeded")
        req = store.request(case, grant, clock, seq)
        port.capture_guard, port.capture_stamp = guards.snapshot(), clock()
        capture_detail = deepcopy(guards.detail)
        start = monotonic()
        worker.submit(req, start)
        reply = wait_for_worker(worker)
        n = reply["result"]
        if (
            reply["identity"] != req.context["identity"]
            or reply["backend"] != "lightnav"
            or n.get("mock")
            or n["status"] != "decoded"
            or any(n[k] != req.job[k] for k in ("episode_id", "decision_id", "clock_epoch"))
            or n["native_selected_frame_indices"] != req.context["bounded_context"]["source_indices"]
        ):
            raise ValueError("invalid native response or frame identity")
        waypoints = np.asarray(n["waypoints"])
        if (
            waypoints.shape != (10, 3)
            or not np.isfinite(waypoints).all()
            or n.get("waypoint_time_base") is not None
            or type(n["decoder_stop"]) is not bool
            or n["decoder_stop"] != bool((waypoints == 0).all())
        ):
            raise ValueError("invalid native path or stop")
        point = target_fraction(n["pointing"])
        pred = dict(
            request_sequence=seq,
            prediction_id=req.job["decision_id"],
            trial_id=case["id"],
            instruction=grant["instruction"],
            request_directory=req.folder.name,
            backend="lightnav",
            mock=False,
            rejection_reason_at_receipt=None,
            source_frame=req.context["current_source"],
            source_image=prediction_source_image(req, n, root),
            target_fraction=point,
            opos_not_visible=n["pointing"].get("opos") == 0,
            native_output=n["native_output"],
            waypoints=n["waypoints"],
            waypoint_convention=n["waypoint_convention"],
            native_stop=n["decoder_stop"],
        )
        if not pred["source_image"]:
            raise ValueError("missing native image binding")
        app.predictions[pred["prediction_id"]] = pred
        # The common decision latency is virtual; measured model wall time is archived separately.
        for _ in range(35):
            clock.advance(0.05)
            if idle_sensor.clearances is not None:
                five_move.EpisodeExecutor.record_clearance(idle_sensor)
        ui.submit_prediction(pred)
        ui.episode = ex.public()
        if ex.state == "IDENTIFYING":
            ui.auto_identify(clock())
            if ex.state == "IDENTIFYING":
                raise RuntimeError(ui.last_error or "automatic enrollment failed to resolve")
        rows.append(
            dict(
                prediction=pred,
                request=req.folder.name,
                sim_s=req.job["decision_time_s"],
                inference_s=reply["inference_duration_s"],
                wall_decision_s=monotonic() - start,
                settled_pose=room.pose.tolist(),
                grounding=(
                    ex.last["grounding"]
                    if ex.last and ex.last["prediction_id"] == pred["prediction_id"]
                    else None
                ),
                capture_guard=port.capture_guard,
                anchors=list(getattr(ex, "anchors", [])),
                anchor_views=getattr(five_move, "ANCHOR_VIEWS", None),
                capture_scan_detail=capture_detail,
                tracked_views=ex.tracked,
                mode_after=ex.mode,
                own_reference_sha256=(ui.ref or {}).get("sha256"),
                state_after=ex.state,
                reason_after=ex.reason,
            )
        )
    final = score(room.pose, case["target"])
    result = dict(
        case=case,
        grant=grant,
        motion="kinematic_measured_response",
        result=ex.public(),
        final_pose=room.pose.tolist(),
        evaluation=final,
        decisions=rows,
        sim_time_s=clock() - 100.0,
        wall_time_s=monotonic() - wall,
        events=store.events,
        camera_grid=clock.history,
    )
    write_json(root / "episode.json", result)
    return result
