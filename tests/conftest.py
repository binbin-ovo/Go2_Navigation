"""Keep optional native LightNav imports local to their test module."""

import importlib
import os
from pathlib import Path
import sys

import pytest


@pytest.fixture(scope="module")
def isolated_native_lightnav():
    source = Path(os.environ["LIGHTNAV_ASSETS"]) / "source-local-v2/src"

    def native_names():
        return [
            name
            for name in sys.modules
            if name == "lightnav" or name.startswith("lightnav.") or name == "lightnav_worker"
        ]

    previous = {name: sys.modules.pop(name) for name in native_names()}
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(source))
            policy = importlib.import_module("lightnav.inference.policies")
            assert Path(policy.__file__).resolve().is_relative_to(source.resolve())
            yield
    finally:
        for name in native_names():
            sys.modules.pop(name)
        sys.modules.update(previous)


# 2026-12-04 stove experiment: the 0.30 m / 20 deg step floors were lowered to 5 cm / 6 deg
# at the operator's request. These tests pin the old floors; they stay visible as xfail until
# the experiment is kept (update them) or reverted (they pass again).
FLOOR_PINNED = (
    "test_application.py::test_mock_episode_matches_publication_before_refactor",
    "test_effective_motion.py::test_stop_absence_terminal_small_motion_and_uncertain_mapping",
    "test_effective_motion.py::test_clearance_reserve_limits_destination_and_current_geometry_age",
    "test_five_move_navigation.py::test_absent_search_then_new_grounded_view_approach_and_distinct_stop",
    "test_five_move_navigation.py::test_alignment_gap_and_hysteresis",
    "test_five_move_navigation.py::test_coarse_alignment_uses_heading_of_curved_path_only_with_clearance",
    "test_five_move_navigation.py::test_rotated_straight_native_path_supports_one_step_toward_a_verified_aligned_target",
    "test_five_move_navigation.py::test_verified_target_that_closes_the_corridor_counts_as_arrival",
    "test_motion_diagnostics.py::test_gap_never_becomes_straight_or_twenty_degrees",
    "test_motion_diagnostics.py::test_gap_boundaries_and_contiguous_support",
)


def pytest_collection_modifyitems(items):
    for item in items:
        if item.nodeid.split("[")[0].removeprefix("tests/") in FLOOR_PINNED:
            item.add_marker(pytest.mark.xfail(reason="pins the step floors removed for the stove experiment", strict=False))
