"""Local subprocess boundary between core Python/OpenCV and the installed MuJoCo environment."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from go2_perception.vln.calibration import load_calibration
from .scene import Kitchen


class RenderProcess:
    # Calibrated rectification runs under the same core interpreter as live image grounding.
    prepare = Kitchen.prepare

    def __init__(self, python, calibration, appearance="matched"):
        self.intr, _ = load_calibration(calibration)
        self.pose = np.zeros(3)
        self.proc = subprocess.Popen(
            [str(python), "-m", "go2_mujoco.renderer", str(calibration), appearance],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={
                **os.environ,
                "PYTHONPATH": os.environ["PYTHONPATH"],
                "GO2_HARDWARE": "0",
                "GO2_SUPERVISED_LIVE": "0",
            },
        )
        try:
            self.versions = json.loads(self.proc.stdout.readline())
        except Exception:
            self.close()
            raise

    def place(self, pose):
        self.pose[:] = pose

    def _ask(self, kind):
        self.proc.stdin.write((json.dumps([kind, self.pose.tolist()], allow_nan=False) + "\n").encode())
        self.proc.stdin.flush()
        shape, typestr, size = json.loads(self.proc.stdout.readline())
        dtype = np.dtype(typestr)
        if dtype not in (np.uint8, np.float64, np.bool_) or not 0 < size <= 16_000_000:
            raise ValueError("invalid renderer buffer")
        pixels = self.proc.stdout.read(size)
        if len(pixels) != size:
            raise EOFError("truncated renderer response")
        return np.frombuffer(pixels, dtype=dtype).reshape(shape)

    def render(self):
        return self._ask("raw_rgb")

    def points(self):
        return self._ask("point_cloud")

    def overlaps(self):
        return bool(self._ask("overlaps").item())

    def clearance(self):
        return float(self._ask("clearance").item())

    def close(self):
        self.proc.stdin.close()
        try:
            status = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.proc.stdout.close()
        if status:
            raise RuntimeError(f"MuJoCo renderer exited with code {status}")


def serve(calibration, appearance):
    import cv2
    import mujoco
    from contextlib import closing

    with closing(Kitchen(calibration, appearance)) as room:
        stream = sys.stdout.buffer
        stream.write(
            (
                json.dumps(
                    dict(
                        mujoco=mujoco.__version__,
                        opencv=cv2.__version__,
                        numpy=np.__version__,
                        python=sys.version.split()[0],
                    )
                )
                + "\n"
            ).encode()
        )
        stream.flush()
        ops = {
            "raw_rgb": room.render,
            "point_cloud": room.points,
            "overlaps": room.overlaps,
            "clearance": room.clearance,
        }
        for line in sys.stdin.buffer:
            kind, pose = json.loads(line)
            room.place(pose)
            array = np.asarray(ops[kind]())
            stream.write((json.dumps([array.shape, array.dtype.str, array.nbytes]) + "\n").encode())
            stream.write(array.tobytes())
            stream.flush()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), sys.argv[2])
