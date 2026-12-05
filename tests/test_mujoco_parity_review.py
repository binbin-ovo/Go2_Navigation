"""Evaluator geometry and diagnosis run without a policy worker."""

from contextlib import closing
from pathlib import Path

import pytest

from go2_mujoco.scene import Kitchen
from review_mujoco_parity import CameraEvidence, surface

ROOT = Path(__file__).resolve().parents[1]


def test_background_and_appliance_attribution():
    assert surface("dishwasher_face17") == "dishwasher"
    assert surface("panel_door") == "panel_cabinet"
    assert surface("bin_lid") == "bin"
    assert surface("tap_bridge") == "background"


def test_native_ray_grid_and_mark_use_the_same_camera():
    pytest.importorskip("mujoco", reason="optional native ray casting in the model environment")
    view = dict(
        rectified=True,
        size_wh=[1280, 720],
        crop_xywh=[0, 0, 1280, 720],
        distortion_model="pinhole_radtan",
        padding_ltrb=[0] * 4,
        K=[[770, 0, 650], [0, 772, 372], [0, 0, 1]],
    )
    with closing(Kitchen(ROOT / "configs/go2_front_camera_calibration.yaml")) as k:
        evidence = CameraEvidence(k)
        front = evidence.read([-0.5, 0, 0], view, [0.5, 0.5])
        assert front["marked_object"] == "dishwasher" and 0.02 < front["fraction"] < 0.2
        away = evidence.read([-0.5, 0, 3.14159265], view, None)
        assert away["target_samples"] == 0 and away["marked_object"] is None
        with pytest.raises(ValueError, match="native image geometry"):
            evidence.read([0, 0, 0], dict(view, crop_xywh=[0, 0, 800, 600]), [0.5, 0.5])


def test_distinguish_no_semantic_mark_from_wrong_surface():
    assert surface("sky") == "background"
    assert surface("rear_door") == "background"
    assert surface("rear_back") == "rear_chair"
