import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO("yolov8n.pt")
exported_path = Path(model.export(format="onnx", imgsz=416, simplify=True))
target_path = MODEL_DIR / "yolov8n.onnx"

shutil.move(str(exported_path), str(target_path))
print(f"Saved ONNX model to {target_path}")
