"""One episode grant, one command owner, at most five single-use action leases."""

from collections import deque
from copy import deepcopy
import math
import time

from go2_perception.navigation import (ANCHOR_ARRIVE_M, ANCHOR_NOISE_M, ANCHOR_RESERVE_M, ANCHOR_STANDOFF_M, FINAL_MIN_CLEAR_M, FORWARD_RATIO_PRIOR,
                                       MAX_EPISODE_SECONDS, MAX_MOVES, MIN_FORWARD, SHORT_REQUEST_M, SHORT_STEP_RATIO, anchor_slow_step, anchor_step, anchor_turn,
                                       area_check,
                                       bounded_number, image_bearing, select_action, supported_ground)
from .motion_profile import INSPECTED, PROFILE, Hold, wrap
from .supervised import (
    FRESHNESS_S,
    MODEL_REVISION,
    age_check,
    capability_check,
    current_checks,
    digest,
    pose_check,
    stop_and_release_verified,
    validate_record,
)
from .supervised_executor import Executor, FakeGuards, result_record

SCHEMA = "go2-five-move-episode-v1"
TRACK_HEADING_RAD = math.radians(12)  # close up, sideways motion shifts the bearing ~8 deg per 0.5 m (2026-12-04 2busw8)
TRACK_TRANSLATION_M = 0.8
TRACK_MAX = 4  # a plain appliance front gives no features for several close views (2026-12-04 X5q1da)
STOP_REVIEW_MAX = 2  # per episode
ANCHOR_LIDAR_RANGE_M = 1.0
ANCHOR_PATH_SLACK_M = 0.30
# A steel appliance front drops out of the scan for seconds at a time and the reading jumps about
# 0.17 m farther (2026-12-05 lnl5yN stood still reading 0.22 and 0.39 m in turn). The nearest
# reading over this window is the one to plan on; a dropout is not free space.
CLOSE_SAMPLE_S = 4.0
HEAD_MARGIN_M = 0.10  # forward_clear_m stops this far in front of the head
ANCHOR_FACE_RAD = math.radians(7)  # a minimum 12 deg turn lands about 10 deg
ANCHOR_TURN_MAX = 3  # per episode: turns back toward the remembered target
# Off: the half-speed step has never run on the robot, and the operator accepted the 0.26-0.30 m
# stop of the 1.0 m/s approach for the demo recordings (2026-12-05). Set to 2 to try it.
SLOW_STEP_MAX = 0  # per episode
PRESEND_REFUSAL_MAX = 2  # per episode: steps refused on clearance before any command was sent
# Target memory: a verified, nearly centred sighting places the target front at forward_clear_m
# plus head (0.40 m) and margin (0.10 m) ahead of base_link along the body axis, in odometry.
CLEARANCE_TO_BASE_M = 0.50
HEAD_M = 0.40
ANCHOR_BEARING_RAD = math.radians(10)  # the 0.5 m corridor covers the target only near the axis
ANCHOR_MAX_CLEAR_M = 2.0  # farther corridor returns are rarely the target
ANCHOR_VIEWS = 3  # median of the latest sightings
# Clear corridor below which no approach step fits, not even the short final step
# (navigation.FINAL_MIN_CLEAR_M). 0.60 m stopped the robot about 0.7 m from the target (2026-12-04 XMR9C4).
ARRIVAL_CLEARANCE_M = FINAL_MIN_CLEAR_M
EMERGENCY_STOP_CODE = 1002  # robot error_code while the remote's emergency stop is latched
TERMINAL = {
    "GOAL_CONFIRMED",
    "MODEL_STOPPED_ARRIVAL_UNVERIFIED",
    "MOVE_BUDGET_EXHAUSTED",
    "BLOCKED_OR_NO_USEFUL_ACTION",
    "SENSOR_OR_CONTROL_FAILURE",
    "OPERATOR_ABORT",
    "EPISODE_DEADLINE",
}


class EpisodeFakeGuards(FakeGuards):
    """Invented observed room for the explicitly synthetic launcher.

    With target_m, the forward corridor ends at an invented target that far from the start,
    so the synthetic episode's final model STOP is confirmed by geometry.
    """

    def __init__(self, *args, target_m=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_m = target_m

    def snapshot(self, observed_s=None):
        snap = super().snapshot(observed_s)
        clear = 3.0 if self.target_m is None else max(0.0, self.target_m - math.hypot(self.x, self.y))
        snap["geometry"].update(
            forward_clear_m=round(clear, 3),
            observed_turn_disc={"radius_m": 0.65, "floor_returns": 50, "obstacle_returns": 0},
        )
        return snap


class EpisodeExecutor(Executor):
    """Authoritative episode state inside the existing lock-owning executor process.

    Only observations cross the dispatch boundary. The child selects and spends the
    action before invoking the audited per-action loop. A fresh process needs a new grant.
    """

    def __init__(self, *args, emit, **kwargs):
        super().__init__(*args, **kwargs)
        self.emit = emit
        self.retain_lock = False
        self.sensor_failure = None
        self.abort_reason = "episode_stop_latched"
        self.grant = None
        self.state = "IDLE"
        self.mode, self.reason, self.outcome = "SEARCH", "awaiting_area_authorization", None
        self.inspected = []  # At most 64 accepted decisions per episode.
        self.target_heading = None  # odometry yaw of the last verified instance
        self.target_xy, self.tracked = None, 0
        self.was_grounded = False  # the previous accepted view showed the verified target
        self.blind_final = False  # the last move was the final step after the target filled the view
        self.stop_reviews = 0  # model STOPs on an unconfirmed centred mark sent back to identification
        self.presend_refusals = 0
        self.slow_steps = 0
        self.clearances = deque(maxlen=200)  # (host time, x, y, yaw, forward_clear_m) while idle
        self.anchor_turns = 0
        self.anchors = []  # odometry (x, y) of the verified target front, one per aligned sighting
        self.attempts, self.views, self.predictions, self.observations = [], [], set(), set()
        self.found, self.aligned = False, False
        self.after = 0.0
        self.last_target = self.last = self.selection = self.previous_outcome = None

    def arrival_review_available(self):
        if not self.last or self.cancelled.is_set() or self.retain_lock:
            return False
        # Before any move the operator is identifying the target, not judging arrival
        # (2026-12-02 m1epuD ended as GOAL_CONFIRMED with 0 moves from the identify step).
        eligible = self.state == "IDENTIFYING" and len(self.attempts) > 0 or self.outcome in (
            "MODEL_STOPPED_ARRIVAL_UNVERIFIED",
            "MOVE_BUDGET_EXHAUSTED",
        )
        return eligible and self.last["exposure_lower_monotonic_s"] > self.after

    def public(self):
        return {
            "schema": SCHEMA,
            "episode_id": self.nonce,
            "state": self.state,
            "mode": self.mode,
            "reason": self.reason,
            "outcome": self.outcome,
            "cleanup_unverified": self.retain_lock,
            "previous_outcome": self.previous_outcome,
            "moves": len(self.attempts),
            "max_moves": self.grant["max_moves"] if self.grant else 5,
            "target": self.grant["target"] if self.grant else None,
            "target_found": self.found,
            "after_monotonic_s": self.after,
            "deadline_monotonic_s": self.grant["deadline"] if self.grant else None,
            "last_observation": self.last,
            "arrival_review_available": self.arrival_review_available(),
            "last_supported_target": self.last_target,
            "selected": self.selection,
            "attempts": deepcopy(self.attempts),
        }

    def publish(self):
        self.emit({"type": "episode_state", "nonce": self.nonce, "episode": self.public()})

    def finish(self, outcome, reason):
        if outcome not in TERMINAL:
            raise ValueError("unknown episode outcome")
        if self.outcome is None:
            self.outcome, self.state, self.reason = outcome, "TERMINAL", reason
            self.publish()

    def interrupt_sensor(self, reason):
        # Called by the IPC reader even while the audited motion loop owns the main thread.
        self.sensor_failure = str(reason)
        self.cancelled.set()

    def poll_radio(self):
        """Latch intervention between model decisions and at existing action guard checks."""
        if not self.live or not self.grant or self.outcome or self.cancelled.is_set():
            return
        remote = self.motion.monitor
        try:
            age_check(remote.remote_t, self.clock(), self.cap["limits"]["state_age_s"], "remote_state")
            if remote.operator_input():
                self.abort_reason = "operator_radio_input"
                self.cancelled.set()
        except (OSError, ValueError, RuntimeError) as exc:
            self.interrupt_sensor(str(exc))

    def tick(self):
        self.poll_radio()
        self.record_clearance()
        if self.cancelled.is_set() and self.outcome is None:
            self.finish(
                "SENSOR_OR_CONTROL_FAILURE" if self.sensor_failure else "OPERATOR_ABORT",
                self.sensor_failure or self.abort_reason,
            )
        elif self.grant and self.clock() >= self.grant["deadline"] and self.outcome is None:
            full = len(self.attempts) == self.grant["max_moves"]
            self.finish("MOVE_BUDGET_EXHAUSTED" if full else "EPISODE_DEADLINE", "episode_deadline_reached")

    def arm(self, grant):
        if self.state != "IDLE" or self.grant is not None or self.cancelled.is_set():
            raise Hold("episode_already_armed_or_closed")
        now = self.clock()
        capability_check(self.cap, live=self.live, wall_s=self.wall())
        if self.cap.get("motion_profile") != PROFILE or self.cap.get("turn_scope") != INSPECTED:
            raise Hold("effective_inspected_profile_required")
        if (
            self.cap["mapping"].get("orientation_basis") != "relative_planar_heading_ccw"
            or "forward" not in self.cap["mapping"]["verified_actions"]
        ):
            raise Hold("verified_forward_and_heading_mapping_required")
        if (
            grant["schema"] != SCHEMA
            or grant["episode_id"] != self.nonce
            or grant["capability_sha256"] != digest(self.cap)
            or grant["area_inspected"] is not True
            or grant["exclusive_and_intervention_confirmed"] is not True
        ):
            raise Hold("invalid_episode_grant")
        for key in (
            "target",
            "operator",
            "instruction",
            "session_id",
            "trial_id",
            "instruction_id",
            "clock_epoch",
        ):
            if not isinstance(grant[key], str) or not 1 <= len(grant[key].strip()) <= 512:
                raise Hold("missing_grant_" + key)
        if grant["instruction"] != f"Go to the {grant['target']} and stop.":
            raise Hold("episode_target_and_instruction_mismatch")
        if type(grant["max_moves"]) is not int or not 1 <= grant["max_moves"] <= MAX_MOVES:
            raise Hold("move_budget_out_of_range")
        bounded_number(grant["alignment_deg"], 8, 18, "alignment_band")
        bounded_number(grant["area_radius_m"], 1.2, 3.0, "area_radius")
        age_check(grant["issued"], now, 1.0, "episode_grant")
        bounded_number(grant["deadline"] - grant["issued"], 5.0, MAX_EPISODE_SECONDS, "episode_duration")
        snap = self.guards.snapshot()
        pose_check(grant["origin"], snap["pose"], self.cap["limits"])
        age_check(grant["origin"]["monotonic_s"], now, self.cap["limits"]["state_age_s"], "area_origin")
        area_check(grant, snap["pose"])
        if self.live and (
            not snap.get("capture_bound_basis") or grant["clock_epoch"] != snap.get("capture_clock_epoch")
        ):
            raise Hold("camera_epoch_or_bound_unverified")
        self.grant, self.after = deepcopy(grant), grant["issued"]
        self.state, self.reason = "OBSERVING", "awaiting_fresh_observation"
        self.emit({"type": "episode_authorization", "nonce": self.nonce, "grant": self.grant})
        self.publish()

    def check_observation(self, proposal, snap):
        g, i, now = self.grant, proposal["identity"], self.clock()
        validate_record("proposal", proposal, 2)
        if proposal["synthetic"] == self.live or any(
            i[k] != g[k] for k in ("session_id", "trial_id", "instruction_id", "instruction", "clock_epoch")
        ):
            raise Hold("episode_instruction_source_or_epoch_changed")
        if self.live and any(
            proposal["model_identity"][key] != MODEL_REVISION for key in ("revision", "processor_revision")
        ):
            raise Hold("unexpected_episode_model")
        bound = i["uncertainty_bound_s"]
        if (
            bound is None
            or not math.isfinite(bound)
            or bound < 0
            or (
                self.live
                and (
                    not snap.get("capture_bound_basis")
                    or snap.get("capture_clock_epoch") != i["clock_epoch"]
                    or snap.get("capture_uncertainty_bound_s") != bound
                )
            )
        ):
            raise Hold("camera_epoch_or_bound_unverified")
        if i["observed_monotonic_s"] - bound <= self.after:
            raise Hold("observation_precedes_settling_or_grant")
        age_check(i["observed_monotonic_s"], now, FRESHNESS_S - bound, "observation")
        age_check(i["received_monotonic_s"], now, FRESHNESS_S, "receipt")
        for key, ttl in (("pose", "state_age_s"), ("geometry", "geometry_age_s")):
            if min(i[key]["monotonic_s"], snap[key]["monotonic_s"]) <= self.after:
                raise Hold("guard_observation_precedes_settling_or_grant")
            if abs(i[key]["monotonic_s"] - i["observed_monotonic_s"]) > self.cap["limits"][ttl]:
                raise Hold("decision_guard_not_bound_to_source")
            age_check(snap[key]["monotonic_s"], now, self.cap["limits"][ttl], key)
        pose_check(i["pose"], snap["pose"], self.cap["limits"])
        area_check(g, snap["pose"], attempts=len(self.attempts))

    def stop_premature(self, proposal):
        """True when LiDAR measures enough clear corridor ahead for another approach step."""
        geo = proposal["identity"]["geometry"]
        return bool(geo.get("available")) and geo.get("forward_clear_m", 0.0) >= ARRIVAL_CLEARANCE_M

    def target_within_reach(self, proposal, evidence):
        """True when the verified target is inside the alignment band and too close for another step."""
        point, geo = proposal["point_fraction"], proposal["identity"]["geometry"]
        if point is None or not geo.get("available"):
            return False
        bearing = image_bearing(point, evidence["camera"], self.cap["mapping"])
        return (abs(bearing) <= math.radians(self.grant["alignment_deg"])
                and geo.get("forward_clear_m", math.inf) < ARRIVAL_CLEARANCE_M)

    def remember_target(self, proposal, evidence):
        geo, pose = proposal["identity"]["geometry"], proposal["identity"]["pose"]
        if not geo.get("available") or geo.get("forward_clear_m", math.inf) >= ANCHOR_MAX_CLEAR_M:
            return
        bearing = image_bearing(proposal["point_fraction"], evidence["camera"], self.cap["mapping"])
        if abs(bearing) > ANCHOR_BEARING_RAD:
            return
        rows = proposal.get("waypoints") or []
        if rows and math.hypot(rows[-1][0], rows[-1][1]) > (
                geo["forward_clear_m"] + CLEARANCE_TO_BASE_M + ANCHOR_PATH_SLACK_M):
            # The model's path runs well past the nearest corridor return: that return is something
            # in the way, not the target (2026-12-05 dkLzK0 "arrived" at a trash bin 0.35 m ahead
            # while its mark was on a cabinet 2 m away).
            return
        # Along the marked direction, not the body axis: a straight-ahead anchor pulled the robot
        # to the fridge beside a dishwasher marked 6 deg right (2026-12-05 OQcLAd).
        d, heading = geo["forward_clear_m"] + CLEARANCE_TO_BASE_M, pose["yaw_rad"] + bearing
        self.anchors.append((pose["x_m"] + d * math.cos(heading), pose["y_m"] + d * math.sin(heading)))

    def anchor_plan(self, proposal):
        """(remaining travel, bearing) to the remembered target, or None when it is not ahead."""
        offset = self.anchor_offset(proposal)
        if offset is None or abs(offset[1]) > math.radians(self.grant["alignment_deg"]):
            return None
        return offset

    def anchor_offset(self, proposal):
        """(remaining travel, bearing) to the remembered target wherever it lies, or None without one."""
        if not self.anchors:
            return None
        recent = self.anchors[-ANCHOR_VIEWS:]
        ax = sorted(a[0] for a in recent)[len(recent) // 2]
        ay = sorted(a[1] for a in recent)[len(recent) // 2]
        pose = proposal["identity"]["pose"]
        dx, dy = ax - pose["x_m"], ay - pose["y_m"]
        bearing = wrap(math.atan2(dy, dx) - pose["yaw_rad"])
        return math.hypot(dx, dy) - HEAD_M - ANCHOR_STANDOFF_M, bearing

    def record_clearance(self):
        """Keep recent standing clearance readings (called from the idle loop, about 20 Hz)."""
        if not self.live or self.grant is None or self.outcome is not None:
            return
        now = time.monotonic()
        if self.clearances and now - self.clearances[-1][0] < 0.05:
            return
        try:
            snap = self.guards.snapshot()
        except Exception:
            return
        geo, pose = snap["geometry"], snap["pose"]
        if geo.get("available") and "forward" in geo.get("directions", ()):
            self.clearances.append((now, pose["x_m"], pose["y_m"], pose["yaw_rad"], geo["forward_clear_m"]))

    def nearest_clear(self, clear, pose):
        """Smallest forward clearance read at this pose during the last CLOSE_SAMPLE_S."""
        since = time.monotonic() - CLOSE_SAMPLE_S
        for t, x, y, yaw, value in self.clearances:
            if (t >= since and math.hypot(x - pose["x_m"], y - pose["y_m"]) <= 0.03
                    and abs(wrap(yaw - pose["yaw_rad"])) <= math.radians(2)):
                clear = min(clear, value)
        return clear

    def forward_ratio(self):
        """Median travelled / requested of this episode's forward moves (the Go2 overshoots)."""
        r = sorted(a["measured"] / a["requested"] for a in self.attempts
                   if a["direction"] == "forward" and a.get("measured") and a["measured"] > 0.05
                   and a["requested"] > SHORT_REQUEST_M)  # short steps do not overshoot
        return min(1.5, max(0.9, r[len(r) // 2])) if r else FORWARD_RATIO_PRIOR

    def track(self, proposal, evidence):
        """Keep an appearance-verified instance through views where features fail (a plain front).

        The native mark must point within TRACK_HEADING_RAD of the odometry heading where the
        instance was last verified, after less than TRACK_TRANSLATION_M of travel, for at most
        TRACK_MAX consecutive views before features must confirm it again (2026-11-23 6t7lPf).
        """
        point = proposal["point_fraction"]
        if (evidence.get("status") != "uncertain" or evidence.get("method") != "reference_inconclusive_seek_view"
                or self.target_heading is None or point is None or self.tracked >= TRACK_MAX):
            return evidence
        pose = proposal["identity"]["pose"]
        moved = math.hypot(pose["x_m"] - self.target_xy[0], pose["y_m"] - self.target_xy[1])
        error = wrap(pose["yaw_rad"] + image_bearing(point, evidence["camera"], self.cap["mapping"])
                     - self.target_heading)
        if moved > TRACK_TRANSLATION_M or abs(error) > TRACK_HEADING_RAD:
            return evidence
        x, y = point
        return dict(evidence, status="supported", method="tracked_instance_heading",
                    roi=[max(0.0, x - 0.05), max(0.0, y - 0.05), min(1.0, x + 0.05), min(1.0, y + 0.05)],
                    tracking={"from_prediction_id": self.last_target["prediction_id"], "heading_error_rad": error,
                              "translation_m": moved, "consecutive": self.tracked + 1})

    def observe(self, message):
        self.tick()
        if self.state != "OBSERVING" or message["episode_id"] != self.nonce:
            raise Hold("inactive_or_wrong_episode")
        p, evidence = message["proposal"], message["evidence"]
        ident = p["identity"]
        if ident["prediction_id"] in self.predictions or ident["observation_id"] in self.observations:
            raise Hold("decision_or_source_already_seen")
        if len(self.predictions) >= 64:
            return self.finish("BLOCKED_OR_NO_USEFUL_ACTION", "decision_limit")
        self.predictions.add(ident["prediction_id"])
        self.observations.add(ident["observation_id"])
        snap = self.guards.snapshot()
        try:
            self.check_observation(p, snap)
        except Hold as exc:
            if str(exc) in (
                "observation_precedes_settling_or_grant",
                "guard_observation_precedes_settling_or_grant",
                "stale_or_future_observation",
                "stale_or_future_receipt",
            ):
                self.reason = str(exc)
                self.emit(
                    {
                        "type": "episode_rejected_observation",
                        "nonce": self.nonce,
                        "reason": self.reason,
                        "prediction_id": ident["prediction_id"],
                    }
                )
                return self.publish()
            raise
        evidence = self.track(p, evidence)
        grounded = supported_ground(self.grant, p, evidence)
        was_grounded, self.was_grounded = self.was_grounded, grounded
        self.inspected.append(dict(ident["pose"]))
        self.found |= grounded
        if not grounded:
            self.aligned = False
        self.mode = "APPROACH" if grounded else "SEARCH"
        self.last = {
            "prediction_id": ident["prediction_id"],
            "observation_id": ident["observation_id"],
            "image_sha256": ident["source_image_sha256"],
            "observed_monotonic_s": ident["observed_monotonic_s"],
            "exposure_lower_monotonic_s": ident["observed_monotonic_s"] - ident["uncertainty_bound_s"],
            "age_at_decision_s": self.clock() - ident["observed_monotonic_s"],
            "grounding": deepcopy(evidence),
            "native_stop": p["native_stop"],
            "point_fraction": p["point_fraction"],
            "waypoints": p["waypoints"],
        }
        if grounded:
            self.last_target = {
                k: self.last[k]
                for k in ("prediction_id", "observation_id", "grounding", "observed_monotonic_s")
            }
            # Odometry heading of the verified instance, so a later SEARCH turns back toward it.
            self.target_heading = ident["pose"]["yaw_rad"] + image_bearing(
                p["point_fraction"], evidence["camera"], self.cap["mapping"])
            self.target_xy = (ident["pose"]["x_m"], ident["pose"]["y_m"])
            self.tracked = self.tracked + 1 if evidence["method"] == "tracked_instance_heading" else 0
        self.emit({"type": "episode_observation", "nonce": self.nonce, "proposal": p, "evidence": evidence})
        geo = ident["geometry"]
        if grounded:
            self.remember_target(p, evidence)
        plan = self.anchor_plan(p)
        if plan is not None:
            # Facing the remembered target: size the step from its odometry position and this
            # episode's measured overshoot, whatever the model marks or stops on now.
            remaining, bearing = plan
            planned, near = p, geo
            if geo.get("available") and geo.get("forward_clear_m", math.inf) <= ANCHOR_LIDAR_RANGE_M:
                # Facing the remembered target at close range, the corridor return is that target:
                # the live reading replaces the remembered distance (0.25 m apart in iJT15l).
                # Plan on a copy; the dispatched proposal stays the one that was observed.
                planned = deepcopy(p)
                near = planned["identity"]["geometry"]
                near["forward_clear_m"] = self.nearest_clear(near["forward_clear_m"], planned["identity"]["pose"])
                remaining = near["forward_clear_m"] - (ANCHOR_STANDOFF_M - HEAD_MARGIN_M)
            if (abs(bearing) > ANCHOR_FACE_RAD and self.anchor_turns < ANCHOR_TURN_MAX
                    and len(self.attempts) < self.grant["max_moves"]):
                # Forward steps drift a few degrees left each; square up to the remembered target
                # before stepping or stopping (2026-12-05 iuSe9e stopped 11 deg off, facing the
                # fridge beside the dishwasher).
                try:
                    selected = anchor_turn(self.grant, self.cap, p, bearing, len(self.attempts))
                except Hold:
                    selected = None
                if selected is not None:
                    self.anchor_turns += 1
                    self.mode, self.blind_final = "APPROACH", False
                    selected.update(remaining_m=remaining, prediction_id=ident["prediction_id"])
                    self.selection, self.aligned = selected, False
                    return self.dispatch(p, evidence, selected)
            if remaining <= ANCHOR_ARRIVE_M:
                return self.finish("MODEL_STOPPED_ARRIVAL_UNVERIFIED", "remembered_target_position_reached")
            if len(self.attempts) >= self.grant["max_moves"]:
                return self.finish("MOVE_BUDGET_EXHAUSTED", "final_view_after_last_attempt")
            ratio = self.forward_ratio()
            selected = None
            if self.slow_steps < SLOW_STEP_MAX:
                try:
                    selected = anchor_slow_step(self.grant, self.cap, planned, len(self.attempts))
                except Hold:
                    selected = None
                if selected is not None:
                    self.slow_steps += 1
            try:
                selected = selected or anchor_step(self.grant, self.cap, planned, remaining, ratio, len(self.attempts))
            except Hold:
                selected = None
            if selected is not None:
                self.mode, self.blind_final = "APPROACH", False
                selected.update(bearing_rad=bearing, remaining_m=remaining, forward_ratio=ratio,
                                prediction_id=ident["prediction_id"])
                self.selection, self.aligned = selected, True
                return self.dispatch(p, evidence, selected)
            if remaining < MIN_FORWARD * SHORT_STEP_RATIO + ANCHOR_ARRIVE_M:
                return self.finish("MODEL_STOPPED_ARRIVAL_UNVERIFIED", "remembered_target_within_step_resolution")
            if (near.get("available") and near.get("forward_clear_m", math.inf) - ANCHOR_RESERVE_M - ANCHOR_NOISE_M
                    < MIN_FORWARD * SHORT_STEP_RATIO):
                # Facing the remembered target with no room for another step: LiDAR has the final
                # say on distance (2026-12-05 iJT15l stood 0.24 m clear, then searched away).
                return self.finish("MODEL_STOPPED_ARRIVAL_UNVERIFIED", "remembered_target_ahead_at_stopping_distance")
        offset = self.anchor_offset(p)
        if (plan is None and offset is not None and not grounded and self.anchor_turns < ANCHOR_TURN_MAX
                and len(self.attempts) < self.grant["max_moves"]):
            # The remembered target is off to one side and nothing verified is in view: turn back to it
            # instead of searching (2026-12-05 ekgEAm drifted to the fridge beside the dishwasher,
            # searched right and walked to the stove).
            try:
                selected = anchor_turn(self.grant, self.cap, p, offset[1], len(self.attempts))
            except Hold:
                selected = None
            if selected is not None:
                self.anchor_turns += 1
                self.mode, self.blind_final = "APPROACH", False
                selected.update(remaining_m=offset[0], prediction_id=ident["prediction_id"])
                self.selection, self.aligned = selected, False
                return self.dispatch(p, evidence, selected)
        lost = (not grounded and (was_grounded or self.blind_final) and self.attempts
                and self.attempts[-1]["direction"] == "forward" and geo.get("available"))
        if lost and (self.blind_final or geo.get("forward_clear_m", math.inf) < ARRIVAL_CLEARANCE_M):
            # The target filled the view after a step toward it and the corridor is too short for
            # another: the robot stands at it (2026-12-04 aplYl6 turned away searching instead).
            return self.finish("MODEL_STOPPED_ARRIVAL_UNVERIFIED", "target_left_view_at_stopping_distance")
        self.blind_final = False
        if (p["native_stop"] and evidence["status"] == "needs_identification" and self.stop_premature(p)
                and self.stop_reviews < STOP_REVIEW_MAX and p["point_fraction"] is not None
                and abs(image_bearing(p["point_fraction"], evidence["camera"], self.cap["mapping"]))
                <= math.radians(self.grant["alignment_deg"])):
            # The model stopped on its centred mark that features did not confirm on this view, with
            # room ahead: identify it again rather than end short (2026-12-04 stove vYKdMy at 0.55 m
            # and JzSUTa at 0.94 m clear). The next view's STOP is then judged on a verified target.
            self.stop_reviews += 1
            p = dict(p, native_stop=False)
        if p["native_stop"]:
            if not (grounded and self.stop_premature(p)):
                return self.finish("MODEL_STOPPED_ARRIVAL_UNVERIFIED", "native_stop")
            # The fisheye makes a near target look reached; LiDAR still sees room to approach
            # (2026-12-04 9eZ1cF stopped visibly short of the dishwasher).
            self.emit({"type": "native_stop_overridden", "nonce": self.nonce,
                       "prediction_id": ident["prediction_id"],
                       "forward_clear_m": p["identity"]["geometry"]["forward_clear_m"]})
            p = dict(p, native_stop=False)
        if len(self.attempts) >= self.grant["max_moves"]:
            return self.finish("MOVE_BUDGET_EXHAUSTED", "final_view_after_last_attempt")
        try:
            selected = select_action(
                self.grant, self.cap, p, evidence, self.views, len(self.attempts), self.aligned,
                inspected=self.inspected, target_heading=self.target_heading, lost_at_target=bool(lost),
            )
        except Hold as exc:
            if grounded and self.target_within_reach(p, evidence):
                # The verified, centred target itself closes the corridor: the robot stands at it
                # (2026-12-04 zs8Y5Z ended "blocked" 0.39 m from the dishwasher it was facing).
                return self.finish("MODEL_STOPPED_ARRIVAL_UNVERIFIED", "verified_target_ahead_within_stopping_distance")
            return self.finish("BLOCKED_OR_NO_USEFUL_ACTION", str(exc))
        if selected.get("review"):
            self.state, self.reason = "IDENTIFYING", selected["reason"]
            return self.publish()
        selected["prediction_id"] = ident["prediction_id"]
        self.blind_final = selected["reason"] == "final_step_after_target_filled_view"
        self.selection, self.aligned = selected, selected["aligned"]
        self.dispatch(p, evidence, selected)

    def dispatch(self, proposal, evidence, selected):
        i, action, g = proposal["identity"], selected["action"], self.grant
        slot = len(self.attempts) + 1
        if self.state != "OBSERVING" or slot > min(MAX_MOVES, g["max_moves"]) or self.cancelled.is_set():
            raise Hold("episode_dispatch_refused")
        binding = {
            "grant": digest(g),
            "slot": slot,
            "proposal": digest(proposal),
            "grounding": digest(evidence),
            "selection": digest(selected),
        }
        action_id = digest(binding)
        if action_id in self.used:
            raise Hold("action_lease_reused")
        self.used.add(action_id)
        expires = min(g["deadline"], self.clock() + self.cap["limits"]["auth_ttl_s"])
        ticket = {
            "nonce": self.nonce,
            "request_id": action_id,
            "proposal": proposal,
            "action": action,
            "authorization": {"authorization_id": action_id, "expires_monotonic_s": expires},
        }
        row = {
            "slot": slot,
            "action_id": action_id,
            "prediction_id": i["prediction_id"],
            "direction": action["direction"],
            "requested": action["magnitude"],
            "unit": action["unit"],
            "mode": self.mode,
            "source": selected["source"],
        }
        if evidence["method"] == "reference_inconclusive_seek_view":
            row["inconclusive_reference"] = evidence["positive_reference"]["reference_sha256"]
        self.attempts.append(row)
        self.views.append({**i["pose"], "attempt": row})
        self.state, self.reason = "MOVING", selected["reason"]
        self.emit(
            {
                "type": "episode_dispatch",
                "nonce": self.nonce,
                "binding": binding,
                "ticket": ticket,
                "selection": selected,
            }
        )
        self.publish()

        def during(snap, progress):
            self.poll_radio()
            if self.cancelled.is_set():
                raise Hold(self.sensor_failure or self.abort_reason)
            if self.clock() >= expires:
                raise Hold("episode_action_deadline")
            area_check(g, snap["pose"], action, progress=progress or 0.0, attempts=slot)
            if (
                action["type"] == "turn"
                and math.hypot(snap["pose"]["x_m"] - i["pose"]["x_m"], snap["pose"]["y_m"] - i["pose"]["y_m"])
                > action["segment"]["translation_budget_m"]
            ):
                raise Hold("turn_drift_exceeds_inspected_envelope")
            if (
                action["type"] == "turn"
                and abs(math.remainder(snap["pose"]["yaw_rad"] - i["pose"]["yaw_rad"], 2 * math.pi))
                > action["segment"]["required_clearance"]
            ):
                raise Hold("turn_heading_exceeds_inspected_envelope")

        def preflight(snap):
            if self.cancelled.is_set():
                raise Hold("operator_abort")
            capability_check(self.cap, live=self.live, wall_s=self.wall())
            self.check_observation(proposal, snap)
            current_checks(snap, action, self.cap, self.clock(), capture=False)
            during(snap, 0.0)

        result = result_record(ticket, not self.live, self.clock())
        try:
            preflight(self.guards.snapshot())
            if self.live:
                result = self.motion(
                    ticket, action, result, self.cancelled, preflight=preflight, area_guard=during
                )
            else:
                result = self._fake_motion(action, result, area_guard=during)
        except Exception as exc:
            result.update(status="failed", reason=str(exc))
        result["ended_monotonic_s"] = self.clock()
        self.retain_lock = (
            self.live
            and result["started_monotonic_s"] is not None
            and not stop_and_release_verified(result)
        )
        self.emit({"type": "result", "nonce": self.nonce, "result": result})
        self.after = result["ended_monotonic_s"]
        m = result.get("motion_measurement", {})
        row.update(
            status=result["status"],
            reason=result["reason"],
            measured=m.get("settled"),
            termination=m.get("termination"),
            outcome=m.get("outcome"),
            no_progress=m.get("outcome") == "no_measurable_progress",
            stop_verified=m.get("stop_verified"),
        )
        validate_record("execution_result", result, 2)
        if self.cancelled.is_set():
            return self.tick()
        if any((e.get("robot_state") or {}).get("error_code") == EMERGENCY_STOP_CODE for e in result["events"]):
            # The remote's emergency stop latches error_code 1002 and freezes the robot standing
            # (docs/GO2_HARDWARE_READINESS.md); say so instead of the controller's generic refusal.
            return self.finish("SENSOR_OR_CONTROL_FAILURE",
                               "robot_emergency_stop_engaged: clear it on the remote, then start a new episode")
        if (result["status"] == "failed" and result["started_monotonic_s"] is None
                and not result["command_send_statuses"] and self.presend_refusals < PRESEND_REFUSAL_MAX
                and "required_geometry_unavailable_or_insufficient" in result["reason"]):
            # Refused on clearance before control was claimed: nothing moved, so decide again on a
            # fresh view instead of ending the episode (2026-12-05 OQcLAd, ShpeM3 ended 0.6 m short).
            self.presend_refusals += 1
            self.state, self.reason = "OBSERVING", "awaiting_view_after_refused_step"
            return self.publish()
        if result["status"] == "failed" or not m.get("stop_verified"):
            return self.finish("SENSOR_OR_CONTROL_FAILURE", result["reason"])
        if any(word in result["reason"].lower() for word in ("operator", "override", "intervention")):
            return self.finish("OPERATOR_ABORT", result["reason"])
        if "episode_action_deadline" in result["reason"] or self.clock() >= g["deadline"]:
            return self.finish("EPISODE_DEADLINE", "episode_or_action_deadline")
        guard_stop = (m.get("stop_verified") and result["status"] == "ended"
                      and (result["reason"].startswith(("required_geometry_unavailable_or_insufficient",
                                                        "observed_turn_disc_unavailable_or_obstructed"))
                           or m.get("termination") == "settled_turn_outside_translation_budget"))
        # A guard that stops a move and verifies the stop ends that move, not the episode: the next
        # decision re-checks every guard on fresh data (2026-12-04 0KZGrH: a momentary forward-geometry
        # dropout at 0.38 m ended an approach 1.5 m along, with 0.96 m clear once still).
        # The same holds for a turn stopped by the turn-disc guard and for a completed turn that
        # drifted past its translation budget (2026-12-05 NPQzXS, cAlDz5: right turns drifted 0.12 m).
        if not guard_stop and m.get("termination") not in ("feedback_trigger", "synthetic_feedback_trigger", "blocked_stall"):
            outcome = (
                "BLOCKED_OR_NO_USEFUL_ACTION"
                if any(term in result["reason"] for term in ("clearance", "inspected_area", "obstructed"))
                else "SENSOR_OR_CONTROL_FAILURE"
            )
            return self.finish(outcome, result["reason"])
        if m.get("outcome") in ("measurement_unavailable", "wrong_direction"):
            return self.finish("SENSOR_OR_CONTROL_FAILURE", m["outcome"])
        settled = self.guards.snapshot()["pose"]
        row.update(settled_pose=settled, decision_pose=i["pose"])
        try:
            area_check(g, settled, attempts=slot)
        except Hold as exc:
            return self.finish("BLOCKED_OR_NO_USEFUL_ACTION", str(exc))
        self.state, self.reason = "OBSERVING", "awaiting_view_after_verified_settling"
        self.publish()

    def review(self, message):
        if (
            self.grant is None
            or message.get("episode_id") != self.nonce
            or not self.last
            or message.get("operator") != self.grant["operator"]
            or message.get("prediction_id") != self.last["prediction_id"]
            or message.get("image_sha256") != self.last["image_sha256"]
        ):
            raise Hold("review_for_wrong_episode_image_or_operator")
        if message["type"] == "episode_identified" and self.state == "IDENTIFYING":
            self.after = self.clock()
            self.state, self.reason = "OBSERVING", "new_view_after_identification"
            self.publish()
        elif message["type"] == "episode_goal" and self.arrival_review_available():
            self.previous_outcome, self.outcome = self.outcome, None
            self.found = True
            self.emit(
                {
                    "type": "episode_human_arrival",
                    **{k: message[k] for k in ("episode_id", "operator", "prediction_id", "image_sha256")},
                }
            )
            self.finish("GOAL_CONFIRMED", "operator_confirmed_arrival_on_named_image")
        else:
            raise Hold("review_incompatible_with_episode_state")
