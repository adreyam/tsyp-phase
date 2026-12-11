"""
Camera vision: the emergency engine's YOLOv8 fire and smoke detector, run by the Brain on Brain-only mock street
cameras (the Triplet C Twin sends no images).

Model    brain/axes/emergency/engine/Emergency-Agent/Fire-Smoke-detection/YOLOv8-Fire-and-Smoke-Detection/
         runs/detect/train/weights/best.pt  (YOLOv8s trained by the team on the Roboflow "fire-8" dataset,
         classes Fire, default, smoke). Two ways to run it, the first that works:
           1. ultralytics + torch (pip install ultralytics), on best.pt;
           2. onnxruntime + numpy + pillow (light, CPU), on best.onnx, the same weights exported once with
              `yolo export model=best.pt format=onnx opset=12` (brain/mocks/cctv/best.onnx).
         Neither installed: vision is off and the Brain says so in its status; nothing else changes.

Cameras  one mock street camera per zone, zN-cam1 (Brain-only, not a Twin device). Each shows a scene: clear,
         smoke or fire; a scene is a short loop of real frames from brain/mocks/cctv/<scene>/ (frames from the
         team's fire-8 test set, CC BY 4.0; the clear frames are crops of the same footage away from any fire).
         Scenarios set the scene with the step {"do": "camera_scene", "zone_id", "scene"}; every run starts clear.

Each scan takes the zone's current frame, runs the detector (a frame is only inferred once: the same file gives
the same answer, so results are cached by file) and returns the detections. The emergency agent reads the scans
(Agent.tick) and decides: fire seen on two scans in a row -> fire situation and a dispatch; smoke only -> watch.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

from .contracts import ZONES

HERE = Path(__file__).resolve()
BRAIN = HERE.parents[2]
CCTV_DIR = BRAIN / "mocks" / "cctv"
PT = BRAIN / "axes/emergency/engine/Emergency-Agent/Fire-Smoke-detection/YOLOv8-Fire-and-Smoke-Detection/runs/detect/train/weights/best.pt"
ONNX = CCTV_DIR / "best.onnx"
NAMES = {0: "Fire", 1: "default", 2: "smoke"}
SCENES = ("clear", "smoke", "fire")


class _Ultralytics:
    name = "YOLOv8 (ultralytics, best.pt)"

    def __init__(self):
        from ultralytics import YOLO                        # optional dependency
        self.m = YOLO(str(PT))

    def __call__(self, path: str, conf: float) -> List[dict]:
        r = self.m.predict(path, imgsz=640, conf=conf, verbose=False)[0]
        return [{"label": NAMES.get(int(b.cls), str(int(b.cls))), "conf": round(float(b.conf), 3),
                 "box": [round(float(x)) for x in b.xyxy[0].tolist()]} for b in r.boxes]


class _Onnx:
    name = "YOLOv8 (onnxruntime, best.onnx)"

    def __init__(self):
        import numpy as np                                  # optional dependencies
        import onnxruntime as ort
        from PIL import Image
        self.np, self.Image = np, Image
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        self.s = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name

    def __call__(self, path: str, conf: float, iou: float = 0.45) -> List[dict]:
        np = self.np
        im = self.Image.open(path).convert("RGB")
        w, h = im.size
        k = 640 / max(w, h)                                  # letterbox to 640 x 640, grey padding (as ultralytics)
        nw, nh = round(w * k), round(h * k)
        canvas = self.Image.new("RGB", (640, 640), (114, 114, 114))
        px, py = (640 - nw) // 2, (640 - nh) // 2
        canvas.paste(im.resize((nw, nh), self.Image.BILINEAR), (px, py))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.s.run(None, {self.inp: x})[0][0]          # (4 + classes, 8400): cx, cy, w, h, class scores
        scores = out[4:]
        cls = scores.argmax(0)
        best = scores.max(0)
        keep = best >= conf
        if not keep.any():
            return []
        b, c, s = out[:4, keep].T, cls[keep], best[keep]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        found = []
        for ci in np.unique(c):                              # non-maximum suppression per class
            idx = np.where(c == ci)[0]
            idx = idx[np.argsort(-s[idx])]
            while len(idx):
                i = idx[0]
                found.append(i)
                if len(idx) == 1:
                    break
                r = idx[1:]
                xx1 = np.maximum(xyxy[i, 0], xyxy[r, 0]); yy1 = np.maximum(xyxy[i, 1], xyxy[r, 1])
                xx2 = np.minimum(xyxy[i, 2], xyxy[r, 2]); yy2 = np.minimum(xyxy[i, 3], xyxy[r, 3])
                inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
                area = lambda a: (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
                idx = r[inter / (area(xyxy[i]) + area(xyxy[r]) - inter + 1e-9) < iou]
        dets = []
        for i in sorted(found, key=lambda i: -s[i]):
            x1, y1, x2, y2 = ((xyxy[i] - [px, py, px, py]) / k).tolist()
            dets.append({"label": NAMES.get(int(c[i]), str(int(c[i]))), "conf": round(float(s[i]), 3),
                         "box": [round(max(0, x1)), round(max(0, y1)), round(min(w, x2)), round(min(h, y2))]})
        return dets


def make_detector():
    errors = []
    for cls in (_Onnx, _Ultralytics):
        try:
            return cls(), None
        except Exception as e:
            errors.append(f"{cls.name}: {type(e).__name__}: {e}"[:160])
    return None, "; ".join(errors)


class CameraVision:
    """Mock street cameras (one per zone) and the YOLOv8 detector that watches them."""

    def __init__(self, conf: float = 0.25, detector=None):
        self.conf = conf
        if detector is not None:
            self.det, self.error = detector, None
        else:
            self.det, self.error = make_detector()
        self.frames = {sc: sorted(str(p) for p in (CCTV_DIR / sc).glob("*.jpg")) for sc in SCENES}
        self.cache: Dict[str, List[dict]] = {}
        self.scene: Dict[str, str] = {z: "clear" for z in ZONES}
        self.since: Dict[str, float] = {z: 0.0 for z in ZONES}
        self.last: Dict[str, dict] = {}
        self.inferences = 0
        self._lock = threading.Lock()

    @property
    def on(self) -> bool:
        return self.det is not None and any(self.frames.values())

    def reset(self) -> None:
        self.scene = {z: "clear" for z in ZONES}
        self.since = {z: 0.0 for z in ZONES}
        self.last.clear()

    def set_scene(self, zone: str, scene: str, t: float = 0.0) -> None:
        if zone not in self.scene or scene not in SCENES:
            raise ValueError(f"camera_scene needs zone-1..zone-6 and one of {SCENES}")
        self.scene[zone], self.since[zone] = scene, t

    def frame(self, zone: str, t: float) -> Optional[str]:
        fr = self.frames.get(self.scene.get(zone, "clear")) or []
        if not fr:
            return None
        # a new frame every 10 simulated seconds, each zone at its own place in the loop
        return fr[(int(max(0.0, t - self.since.get(zone, 0.0)) // 10) + ZONES.index(zone)) % len(fr)]

    def detect(self, path: str) -> List[dict]:
        with self._lock:
            if path not in self.cache:
                self.cache[path] = self.det(path, self.conf)
                self.inferences += 1
            return self.cache[path]

    def scan(self, zone: str, t: float) -> Optional[dict]:
        if not self.on:
            return None
        path = self.frame(zone, t)
        if path is None:
            return None
        dets = self.detect(path)
        fire = max([d["conf"] for d in dets if d["label"] == "Fire"], default=0.0)
        smoke = max([d["conf"] for d in dets if d["label"] == "smoke"], default=0.0)
        try:
            from PIL import Image
            with Image.open(path) as im:
                size = list(im.size)
        except Exception:
            size = [640, 640]
        r = {"zone": zone, "camera": f"z{zone[-1]}-cam1", "frame": os.path.basename(path), "scene": self.scene[zone],
             "size": size,
             "t": t, "fire": fire, "smoke": smoke, "detections": dets[:5], "model": self.det.name}
        self.last[zone] = r
        return r

    def status(self) -> dict:
        return {"on": self.on, "model": self.det.name if self.det else None, "error": self.error,
                "frames": {k: len(v) for k, v in self.frames.items()}, "inferences": self.inferences,
                "scenes": {z: s for z, s in self.scene.items() if s != "clear"},
                "last": {z: {k: v for k, v in r.items() if k != "detections"} | {"detections": r["detections"][:3]}
                         for z, r in self.last.items() if r["fire"] or r["smoke"]}}
