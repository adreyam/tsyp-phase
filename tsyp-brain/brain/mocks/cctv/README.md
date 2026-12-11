# Mock street cameras (Brain-only)

The Triplet C Twin sends no images, so the Brain has one mock street camera per zone (`zN-cam1`) for its YOLOv8 fire
and smoke detector (`brain/src/citybrain/vision.py`). A scenario sets what a camera shows with the step
`{"do": "camera_scene", "zone_id": "zone-4", "scene": "fire"}`.

- `fire/`, `smoke/`: frames from the test and validation sets of the team's training data
  (`brain/axes/emergency/engine/.../YOLOv8-Fire-and-Smoke-Detection/datasets/fire-8`, Roboflow "fire-wrpgm" v8,
  CC BY 4.0, https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8).
- `clear/`: crops of training frames from the same dataset, taken away from every labelled fire or smoke box. On
  each one, the model detects nothing at a confidence of 0.15 or more.
- `best.onnx`: the team's `runs/detect/train/weights/best.pt` (YOLOv8s; classes Fire, default and smoke), exported
  once with `yolo export model=best.pt format=onnx opset=12 imgsz=640`. It runs on CPU with onnxruntime, so the Brain
  needs no torch. If `ultralytics` is installed and the ONNX copy is missing, the Brain runs best.pt directly.
