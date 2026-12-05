"""Static metric kitchen, calibrated RGB and synthetic scan returns. MuJoCo loads on demand."""

import math
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from go2_perception.vln.calibration import load_calibration
from go2_perception.vln.model_preprocessing import calibrated_view
from go2_perception.vln.observation import Go2VLNObservation, Stamp, VisualObservation
from go2_perception.vln.simulation import CameraRoom

# Front x, center y, width y, depth x, height z, metres. The front points into the room (-x).
OBJECTS = {
    "dishwasher": (2.00, 0.00, 0.60, 0.60, 0.85),
    "fridge": (1.90, 0.76, 0.84, 0.72, 1.82),
    "stove": (1.98, -2.15, 0.72, 0.64, 0.90),
    "panel_cabinet": (2.00, -0.63, 0.64, 0.62, 0.85),
    "bin": (0.35, -1.40, 0.38, 0.36, 0.65),
    "cabinet": (2.00, -1.29, 0.64, 0.64, 0.85),
    "far_cabinet": (2.00, -2.91, 0.64, 0.64, 0.85),
    "table": (-0.74, -2.30, 0.96, 1.22, 0.88),
    "rear_chair": (-2.68, -0.82, 0.48, 0.48, 0.87),
    "chair": (0.95, -2.20, 0.46, 0.47, 0.89),
}
CAMERA_X, CAMERA_Z, WIDE_FOV_Y = 0.335, 0.280, 76.0
HEAD_M = 0.40
TARGETS = tuple(OBJECTS)


def kitchen_xml(appearance="matched"):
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
    if appearance not in ("matched", "flat"):
        raise ValueError("unknown visual condition")
    if appearance == "matched":
        for name in ("steel", "tile"):
            old = asset.find(f"texture[@name='{name}']")
            if old is not None:
                asset.remove(old)
            elem(asset, "texture", name=name, type="2d", file=name + ".png")
            material = asset.find(f"material[@name='{name}']")
            material.set("texture", name)
            material.set("texrepeat", "0.65 0.65" if name == "tile" else "1 1")
            material.set("texuniform", "true" if name == "tile" else "false")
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
    for i, y in enumerate((-0.63, -1.29, -2.91)):
        prefix = "panel" if i == 0 else f"cabinet{i}"
        box(prefix + "_body", (2.32, y, 0.425), (0.32, 0.32, 0.425), "white", solid=True)
        box(prefix + "_door", (1.997, y, 0.47), (0.009, 0.312, 0.37), "white")
        box(prefix + "_pull", (1.969, y, 0.77), (0.018, 0.087, 0.009), "trim")
        box(f"counter{i}", (2.33, y, 0.873), (0.35, 0.34, 0.025), "white", solid=True)
    for i, y in enumerate((-1.67, -0.96, -0.25)):
        box(f"upper{i}", (2.48, y, 1.83), (0.17, 0.34, 0.33), "white", solid=True)
        box(f"upper_insert{i}", (2.30, y, 1.83), (0.009, 0.285, 0.277), "white")
        box(f"upper_pull{i}", (2.278, y - 0.23, 1.63), (0.014, 0.008, 0.062), "trim")
    for name in ("dishwasher", "fridge", "stove"):
        x, y, w, d, h = OBJECTS[name]
        box(
            name,
            (x + d / 2, y, h / 2),
            (d / 2, w / 2, h / 2),
            "steel",
            solid=True,
        )
        box(name + "_kick", (x - 0.003, y, 0.046), (0.004, w * 0.49, 0.045), "dark")
    box("back_wall_tile", (2.63, -0.83, 1.19), (0.012, 1.91, 0.28), "trim")
    box("side_door", (2.62, 1.73, 1.04), (0.019, 0.47, 1.04), "dark")
    box("rear_door", (-3.827, -0.98, 1.03), (0.017, 0.43, 1.03), "white")
    box("rear_handle", (-3.792, -0.66, 0.95), (0.025, 0.065, 0.012), "trim")
    # Rear-facing view of a second chair, including open space between the legs.
    box("rear_seat", (-2.44, -0.82, 0.45), (0.24, 0.24, 0.025), "enamel", solid=True)
    for idx, (x, y) in enumerate(((-2.23, -1.02), (-2.23, -0.62), (-2.65, -1.02), (-2.65, -0.62))):
        cylinder(
            f"rear_leg{idx}", (x, y, 0), (x, y, 0.45 if idx < 2 else 0.82), 0.021, "oak", solid=True
        )
    box("rear_back", (-2.64, -0.82, 0.78), (0.03, 0.24, 0.085), "enamel", solid=True)
    # Baked broad luminance gradients on the steel front, shared mesh in both visual conditions.
    for name in ("dishwasher", "fridge"):
        x, y, width, _, h = OBJECTS[name]
        for stripe in range(48):
            t = (stripe + 0.5) / 48
            luma = 0.51 + 0.17 * math.sin(2 * math.pi * t + 0.35) + 0.12 * math.cos(4 * math.pi * t)
            mat = f"face_{name}_{stripe}"
            rgb = (luma * 0.94, luma, luma * 1.03) if appearance == "matched" else (0.64, 0.65, 0.65)
            elem(asset, "material", name=mat, rgba=vec((*rgb, 1)), specular=".39", shininess=".55")
            box(
                name + f"_face{stripe}",
                (x - 0.001, y + width * (t - 0.5), 0.5 * (h + 0.09)),
                (0.001, width / 96 + 0.00006, 0.5 * (h - 0.09)),
                mat,
            )
    box("dish_controls", (1.991, 0, 0.802), (0.012, 0.292, 0.034), "steel")
    box("dish_recess", (1.972, 0, 0.766), (0.013, 0.130, 0.013), "dark")
    box("dish_handle", (1.949, 0, 0.783), (0.013, 0.180, 0.009), "trim")
    for i in range(4):
        box(f"dish_led{i}", (1.977, -0.20 + i * 0.018, 0.81), (0.002, 0.004, 0.002), "dark")
    box("dish_worktop", (2.31, 0, 0.878), (0.34, 0.315, 0.022), "white")
    box("freezer_seam", (1.893, 0.76, 0.57), (0.009, 0.416, 0.009), "dark")
    box("fridge_gasket", (1.893, 0.74, 1.18), (0.009, 0.005, 0.60), "trim")
    for i, y in enumerate((0.703, 0.785)):
        cylinder(f"fridge_handle{i}", (1.845, y, 0.84), (1.845, y, 1.29), 0.012, "trim")
    # Countertop silhouettes and the sink visible above the appliance in the recorded kitchen.
    cylinder("tap_upright", (2.44, -0.05, 0.90), (2.44, -0.05, 1.15), 0.014, "trim")
    cylinder("tap_bridge", (2.44, -0.05, 1.15), (2.32, -0.05, 1.15), 0.014, "trim")
    for i, y in enumerate((-1.51, -1.44, -0.85, 0.25, 1.63, 2.45)):
        z = 0.07 + 0.035 * (i % 3)
        cylinder(
            f"bottle{i}", (2.47, y, 0.90), (2.47, y, 0.90 + z), 0.027, ("blue", "white", "dark")[i % 3]
        )
    box("bin_body", (0.53, -1.40, 0.315), (0.18, 0.19, 0.315), "dark", solid=True)
    box("bin_lid", (0.53, -1.40, 0.64), (0.19, 0.20, 0.02), "trim", solid=True)
    box("table_top", (-0.13, -2.30, 0.84), (0.61, 0.48, 0.036), "oak", solid=True)
    for i, (x, y) in enumerate(((-0.68, -2.72), (0.42, -2.72), (-0.68, -1.88), (0.42, -1.88))):
        cylinder(f"table_leg{i}", (x, y, 0), (x, y, 0.81), 0.03, "trim", solid=True)
    for i, y in enumerate((-0.86, -0.51, -0.20)):
        box(f"bag{i}", (-3.51, y, 0.22), (0.18, 0.14, 0.22), "oak" if i == 1 else "red", solid=True)
    box("oven_black_door", (1.966, -2.15, 0.41), (0.019, 0.321, 0.247), "dark")
    box("oven_glass", (1.944, -2.15, 0.418), (0.005, 0.265, 0.175), "glass")
    box("oven_handle", (1.912, -2.15, 0.69), (0.015, 0.293, 0.013), "trim")
    box("hob", (2.29, -2.15, 0.91), (0.316, 0.35, 0.012), "dark")
    for i in range(4):
        y = -2.15 + (0.15 if i % 2 else -0.15)
        x = 2.29 + (0.15 if i // 2 else -0.15)
        cylinder(f"burner{i}", (x, y, 0.92), (x, y, 0.928), 0.096, "trim")
        cylinder(f"burner_cap{i}", (x, y, 0.929), (x, y, 0.936), 0.074, "dark")
        y = -2.15 + 0.15 * (i - 1.5)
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
        diffuse=".56 .55 .54",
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
            diffuse=".46 .45 .43",
            castshadow="true" if not i else "false",
        )
    proxy = elem(world, "body", name="camera_proxy", mocap="true")
    elem(
        proxy,
        "geom",
        name="proxy_collision",
        type="box",
        size=".35 .20 .12",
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


def scene_assets(appearance):
    """Seeded material maps. Broad bands approximate steel reflections baked into the surface."""
    if appearance == "flat":
        return {}
    rng = np.random.default_rng(127)
    y, x = np.indices((256, 512))
    wood = 5 * np.sin(x / 4 + 0.9 * np.sin(y / 45)) + 3 * np.sin(x / 2.7 + y / 92)
    planks = (x // 52 % 3) * 3 - 21 * ((x % 52 == 0) | ((y + 71 * (x // 52)) % 246 == 0))
    tone = 12 * np.cos(2 * np.pi * x / 512) + 39 * np.cos(4 * np.pi * x / 512 + 0.21 * np.sin(y / 46))
    tones = {
        "tile": ([173, 143, 110], wood + planks + rng.normal(0, 1, (256, 512))),
        "steel": ([170, 177, 181], tone + rng.normal(0, 2, (256, 1))),
    }
    assets = {}
    for name, (color, delta) in tones.items():
        rgb = np.clip(np.asarray(color) + delta[:, :, None], 0, 255).astype(np.uint8)
        ok, png = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise ValueError("texture encoding failed")
        assets[name + ".png"] = png.tobytes()
    return assets


class Kitchen(CameraRoom):
    def __init__(self, calibration, appearance="matched"):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(
            kitchen_xml(appearance), assets=scene_assets(appearance)
        )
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

    def clearance(self):
        # Signed separation of proxy and actual solid mesh at this pose (floor excluded).
        return min(
            self.mj.mj_geomDistance(self.model, self.data, self.proxy, i, 0.16, None)
            for i in range(self.model.ngeom)
            if i != self.floor and self.model.geom_group[i] == 0
        )

    def overlaps(self):
        return self.clearance() < 0
