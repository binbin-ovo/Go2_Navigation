"""Static metric kitchen, calibrated RGB and synthetic scan returns. MuJoCo loads on demand."""

import math
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from .calibration import load_calibration
from .model_preprocessing import calibrated_view
from .observation import Go2VLNObservation, Stamp, VisualObservation
from .simulation import CameraRoom

# Front x, center y, width y, depth x, height z, metres. The front points into the room (-x).
OBJECTS = {
    "dishwasher": (2.00, 0.00, 0.60, 0.60, 0.85),
    "fridge": (1.90, 0.76, 0.84, 0.72, 1.82),
    "stove": (1.98, -0.72, 0.72, 0.64, 0.90),
    "chair": (0.95, -2.20, 0.46, 0.47, 0.89),
}
CAMERA_X, CAMERA_Z, WIDE_FOV_Y = 0.335, 0.280, 76.0
HEAD_M = 0.40
TARGETS = tuple(OBJECTS)


def kitchen_xml():
    """Construct the scene once. Group 0 is solid; 1 is surface detail; 3 is the invisible proxy."""
    root = ET.Element("mujoco", model="metric kitchen")
    elem = ET.SubElement
    visual = elem(root, "visual")
    elem(visual, "global", offwidth="1280", offheight="720")
    elem(visual, "quality", shadowsize="1024", offsamples="2")
    elem(visual, "headlight", ambient=".22 .22 .23", diffuse=".32 .32 .32", specular=".08 .08 .08")
    asset = elem(root, "asset")
    elem(
        asset,
        "texture",
        name="tile",
        type="2d",
        builtin="checker",
        rgb1=".64 .61 .55",
        rgb2=".60 .57 .51",
        width="128",
        height="128",
        mark="edge",
        markrgb=".43 .42 .39",
    )
    elem(asset, "material", name="tile", texture="tile", texrepeat="1.6 1.6", texuniform="true")
    for name, color, shiny in (
        ("paint", ".86 .83 .73", ".05"),
        ("oak", ".53 .32 .17", ".18"),
        ("steel", ".66 .68 .68", ".38"),
        ("enamel", ".83 .85 .83", ".25"),
        ("dark", ".075 .082 .085", ".25"),
        ("glass", ".095 .13 .15", ".72"),
        ("trim", ".44 .46 .47", ".55"),
        ("white", ".93 .91 .82", ".08"),
        ("blue", ".12 .32 .48", ".15"),
        ("red", ".58 .16 .12", ".15"),
    ):
        elem(asset, "material", name=name, rgba=color + " 1", specular=shiny, shininess=shiny)
    world = elem(root, "worldbody")

    def vec(values):
        return " ".join(f"{v:.6g}" for v in values)

    def box(name, pos, half, material, *, solid=False):
        elem(
            world,
            "geom",
            name=name,
            type="box",
            pos=vec(pos),
            size=vec(half),
            material=material,
            group="0" if solid else "1",
        )

    def cylinder(name, a, b, radius, material, solid=False):
        elem(
            world,
            "geom",
            name=name,
            type="cylinder",
            fromto=vec((*a, *b)),
            size=str(radius),
            group="0" if solid else "1",
            material=material,
        )

    elem(world, "geom", name="floor", type="plane", size="8 8 .1", material="tile")
    box("backsplash", (2.72, 0, 1.55), (0.07, 4.15, 1.55), "paint", solid=True)
    for i, y in enumerate((-4.12, 4.12)):
        box(f"side{i}", (-0.54, y, 1.55), (3.32, 0.06, 1.55), "paint", solid=True)
    box("rear_wall", (-3.91, 0, 1.55), (0.06, 4.15, 1.55), "paint", solid=True)
    for i, y in enumerate((-2.32, -1.65, 1.64, 2.34, 3.04)):
        box(f"cabinet{i}", (2.35, y, 0.42), (0.31, 0.32, 0.42), "oak", solid=True)
        box(f"raised_panel{i}", (2.03, y, 0.43), (0.012, 0.26, 0.33), "oak")
        box(f"pull{i}", (2.00, y, 0.70), (0.02, 0.08, 0.008), "trim")
        box(f"counter{i}", (2.33, y, 0.873), (0.35, 0.34, 0.025), "dark", solid=True)
    for i, y in enumerate((-1.67, -0.96, -0.25, 1.66, 2.37)):
        box(f"upper{i}", (2.48, y, 1.83), (0.17, 0.34, 0.33), "oak", solid=True)
        box(f"upper_insert{i}", (2.30, y, 1.83), (0.009, 0.285, 0.277), "oak")
        box(f"upper_pull{i}", (2.278, y - 0.23, 1.63), (0.014, 0.008, 0.062), "trim")
    for name in ("dishwasher", "fridge", "stove"):
        x, y, w, d, h = OBJECTS[name]
        box(
            name,
            (x + d / 2, y, h / 2),
            (d / 2, w / 2, h / 2),
            "enamel" if name == "fridge" else "steel",
            solid=True,
        )
        box(name + "_kick", (x - 0.003, y, 0.046), (0.004, w * 0.49, 0.045), "dark")
    box("dish_controls", (1.991, 0, 0.802), (0.012, 0.292, 0.034), "steel")
    box("dish_recess", (1.972, 0, 0.766), (0.013, 0.130, 0.013), "dark")
    box("dish_handle", (1.949, 0, 0.783), (0.013, 0.180, 0.009), "trim")
    for i in range(4):
        box(f"dish_led{i}", (1.977, -0.20 + i * 0.018, 0.81), (0.002, 0.004, 0.002), "dark")
    box("dish_worktop", (2.31, 0, 0.878), (0.34, 0.315, 0.022), "dark")
    box("freezer_seam", (1.893, 0.76, 0.57), (0.009, 0.416, 0.009), "dark")
    box("fridge_gasket", (1.893, 0.74, 1.18), (0.009, 0.005, 0.60), "trim")
    for i, y in enumerate((0.703, 0.785)):
        cylinder(f"fridge_handle{i}", (1.845, y, 0.84), (1.845, y, 1.29), 0.012, "trim")
    box("water_dispenser", (1.888, 1.014, 1.12), (0.015, 0.094, 0.135), "dark")
    box("disp_tray", (1.861, 1.014, 1.04), (0.016, 0.079, 0.011), "trim")
    for i, (y, z, mat) in enumerate(
        (
            (0.48, 1.44, "white"),
            (0.57, 1.63, "blue"),
            (0.93, 1.62, "white"),
            (0.52, 0.93, "white"),
            (0.97, 0.76, "blue"),
        )
    ):
        box(f"fridge_memo{i}", (1.888, y, z), (0.004, 0.056, 0.075), mat)
        box(f"magnet{i}", (1.878, y, z + 0.059), (0.009, 0.014, 0.014), "red")
        for j in range(3):
            box(
                f"memo_line{i}_{j}", (1.882, y, z - 0.018 * j), (0.002, 0.031 - 0.005 * j, 0.002), "trim"
            )
    box("oven_black_door", (1.966, -0.72, 0.41), (0.019, 0.321, 0.247), "dark")
    box("oven_glass", (1.944, -0.72, 0.418), (0.005, 0.265, 0.175), "glass")
    box("oven_handle", (1.912, -0.72, 0.69), (0.015, 0.293, 0.013), "trim")
    box("hob", (2.29, -0.72, 0.91), (0.316, 0.35, 0.012), "dark")
    for i in range(4):
        y = -0.72 + (0.15 if i % 2 else -0.15)
        x = 2.29 + (0.15 if i // 2 else -0.15)
        cylinder(f"burner{i}", (x, y, 0.92), (x, y, 0.928), 0.096, "trim")
        cylinder(f"burner_cap{i}", (x, y, 0.929), (x, y, 0.936), 0.074, "dark")
        y = -0.72 + 0.15 * (i - 1.5)
        cylinder(f"oven_knob{i}", (1.945, y, 0.80), (1.976, y, 0.80), 0.032, "dark")
    x, y, w, d, h = OBJECTS["chair"]
    box("chair_seat", (x + d / 2, y, 0.446), (d / 2, w / 2, 0.025), "oak", solid=True)
    for i in range(4):
        lx = x + (0.034 if i < 2 else d - 0.034)
        ly = y + (-1 if i % 2 else 1) * (w / 2 - 0.034)
        box(f"chair_leg{i}", (lx, ly, 0.21), (0.021, 0.021, 0.21), "oak", solid=True)
    for i, dy in enumerate((-0.19, 0.19)):
        box(f"chair_upright{i}", (x + d - 0.024, y + dy, 0.67), (0.024, 0.019, 0.22), "oak", solid=True)
    for i, z in enumerate((0.72, 0.84)):
        box(f"chair_slat{i}", (x + d - 0.024, y, z), (0.022, 0.185, 0.037), "oak", solid=True)
    elem(
        world,
        "light",
        name="window_fill",
        pos="-2.9 -1.9 2.15",
        dir="1 .24 -.32",
        directional="true",
        diffuse=".83 .81 .77",
        specular=".27 .26 .23",
        castshadow="false",
    )
    for i, (x, y) in enumerate(((-1, -1), (1.4, 2.8), (-2, 2.8))):
        elem(
            world,
            "light",
            name=f"light{i}",
            pos=vec((x, y, 2.85)),
            dir="0 0 -1",
            diffuse=".62 .60 .57",
            castshadow="true" if not i else "false",
        )
    proxy = elem(world, "body", name="camera_proxy", mocap="true")
    elem(
        proxy,
        "geom",
        name="proxy_collision",
        type="box",
        size=".35 .155 .12",
        pos=".05 0 0",
        rgba="0 0 0 0",
        group="3",
    )
    elem(
        proxy,
        "camera",
        name="rgb",
        pos=vec((CAMERA_X, 0, CAMERA_Z - 0.25)),
        xyaxes="0 -1 0 0 0 1",
        fovy=str(WIDE_FOV_Y),
    )
    return ET.tostring(root, encoding="unicode")


def starts(seed=20261204, per_target=20):
    rows = []
    rng = np.random.default_rng(seed)
    for i in range(per_target):
        for target in TARGETS:
            x, y, *_ = OBJECTS[target]
            radius, lateral, yaw = rng.uniform(2, 3), rng.uniform(-0.3, 0.3), rng.uniform(-20, 20)
            along = math.sqrt(radius**2 - lateral**2)
            rows.append(
                dict(
                    id=f"{target}-{i + 1:02d}",
                    target=target,
                    range_m=radius,
                    lateral_m=lateral,
                    yaw_error_deg=yaw,
                    motion_seed=int(rng.integers(2**32)),
                    pose=[x - along, y + lateral, math.atan2(-lateral, along) + math.radians(yaw)],
                )
            )
    return rows


def score(pose, target):
    """Independent final head-to-footprint distance and central heading ray intersection."""
    x, y, a = pose
    forward = np.array([math.cos(a), math.sin(a)])
    head = np.array([x, y]) + HEAD_M * forward
    objects = {}
    for name, (front, cy, w, d, _) in OBJECTS.items():
        low, high = np.array([front, cy - w / 2]), np.array([front + d, cy + w / 2])
        distance = float(np.linalg.norm(head - np.clip(head, low, high)))
        near, far = 0.0, math.inf
        for axis in range(2):
            if abs(forward[axis]) < 1e-10:
                if not low[axis] <= head[axis] <= high[axis]:
                    far = -math.inf
            else:
                ends = sorted((np.array([low[axis], high[axis]]) - head[axis]) / forward[axis])
                near, far = max(near, ends[0]), min(far, ends[1])
        objects[name] = dict(distance_m=distance, entry_m=float(near) if far >= near else None)
    hits = [(m["entry_m"], n) for n, m in objects.items() if m["entry_m"] is not None]
    facing = min(hits)[1] if hits else None
    arrived = facing if facing and objects[facing]["distance_m"] <= 0.50 else None
    return dict(
        distance_m=objects[target]["distance_m"],
        facing=facing,
        arrived_at=arrived,
        success=arrived == target,
        wrong_object=arrived if arrived and arrived != target else None,
        objects=objects,
    )


class Kitchen(CameraRoom):
    def __init__(self, calibration):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(kitchen_xml())
        self.data = mujoco.MjData(self.model)
        self.proxy = self.model.geom("proxy_collision").id
        self.floor = self.model.geom("floor").id
        self.pose = np.zeros(3)
        self.renderer = None
        self._place()
        self.intr, _ = load_calibration(calibration)
        w, h = self.intr.width, self.intr.height
        yy, xx = np.indices((h, w), dtype=np.float32)
        pixels = np.stack([xx, yy], axis=-1)
        rays = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), self.intr.K, self.intr.D).reshape(
            h, w, 2
        )
        focal = 0.5 * h / math.tan(math.radians(WIDE_FOV_Y) / 2)
        self.raw_map = (rays * focal + [(w - 1) / 2, (h - 1) / 2]).astype(np.float32)
        if not ((self.raw_map >= 0).all() and (self.raw_map < [w - 1, h - 1]).all()):
            raise ValueError("wide camera does not cover the calibrated sensor")
        # Uniform elevation sampling avoids over-weighting vertical surfaces near the proxy.
        offsets = np.unique(np.r_[np.arange(-150, 151, 3), np.arange(-15, 15.5, 0.5)])
        angles = np.deg2rad(offsets)
        pitch = np.deg2rad(np.arange(-45.0, 9.0, 0.25))
        az, el = np.meshgrid(angles, pitch)
        self.beams = np.stack(
            [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], axis=-1
        ).reshape(-1, 3)
        self.mask = np.array([1, 0, 0, 0, 0, 0], np.uint8)

    def place(self, pose):
        self.pose[:] = pose
        self._place()

    def render(self):
        """Raw RGB in the measured equidistant pixel convention."""
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, height=self.intr.height, width=self.intr.width)
        self.renderer.update_scene(self.data, camera="rgb")
        return cv2.remap(self.renderer.render(), self.raw_map, None, cv2.INTER_LINEAR)

    def prepare(self, raw, stamp):
        k = self.intr
        v = VisualObservation(
            raw,
            k.camera_frame,
            Stamp(stamp, "kitchen_sim", "host_receipt"),
            intrinsics_status=k.status,
            K=k.K,
            D=k.D,
            intrinsics_size=(k.width, k.height),
            distortion_model=k.model,
            source="mujoco_simulated_equidistant",
        )
        return calibrated_view(Go2VLNObservation(v, None, None, clock_epoch="kitchen_sim"))

    def points(self):
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        world = self.beams @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        n = len(world)
        ids, dist = np.empty(n, np.int32), np.empty(n)
        self.mj.mj_multiRay(
            self.model,
            self.data,
            np.array([x, y, 0.30]),
            world.ravel(),
            self.mask,
            1,
            -1,
            ids,
            dist,
            n,
            4.0,
        )
        keep = (dist > 0) & (dist <= 4.0)
        return self.beams[keep] * dist[keep, None]

    def overlaps(self):
        for i in range(self.model.ngeom):
            if i != self.floor and self.model.geom_group[i] == 0:
                if self.mj.mj_geomDistance(self.model, self.data, self.proxy, i, 0.005, None) < 0:
                    return True
        return False
