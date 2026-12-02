import base64
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODEL_PATH = ROOT_DIR / "model" / "yolov8n.onnx"

CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

app = FastAPI(title="YOLOv8 COCO Object Counter")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

session: Optional[ort.InferenceSession] = None
input_name: str = ""
input_height: int = 416
input_width: int = 416


@app.on_event("startup")
def load_model() -> None:
    global session, input_name, input_height, input_width
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    inp = session.get_inputs()[0]
    input_name = inp.name
    shape = inp.shape
    input_height = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 416
    input_width = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 416


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(img_bgr, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    return np.expand_dims(blob, axis=0)


def postprocess_and_draw(
    img_bgr: np.ndarray,
    preds: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int], int]:
    orig_h, orig_w = img_bgr.shape[:2]
    scale_x = orig_w / input_width
    scale_y = orig_h / input_height

    out = np.squeeze(preds, axis=0)
    if out.shape[0] == 84:
        out = out.T

    boxes_xywh = out[:, :4]
    class_scores = out[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    max_scores = class_scores[np.arange(len(class_ids)), class_ids]

    mask = max_scores >= CONF_THRESHOLD
    boxes_xywh = boxes_xywh[mask]
    class_ids = class_ids[mask]
    max_scores = max_scores[mask]

    if len(boxes_xywh) == 0:
        return img_bgr, {}, 0

    boxes_for_nms = []
    boxes_xyxy = []
    for cx, cy, w, h in boxes_xywh:
        x1 = max(0, int((cx - w / 2.0) * scale_x))
        y1 = max(0, int((cy - h / 2.0) * scale_y))
        bw = max(1, int(w * scale_x))
        bh = max(1, int(h * scale_y))
        boxes_for_nms.append([x1, y1, bw, bh])
        boxes_xyxy.append((x1, y1, min(orig_w - 1, x1 + bw), min(orig_h - 1, y1 + bh)))

    indices = cv2.dnn.NMSBoxes(
        boxes_for_nms,
        max_scores.tolist(),
        CONF_THRESHOLD,
        IOU_THRESHOLD,
    )

    if len(indices) == 0:
        return img_bgr, {}, 0

    counts: Counter = Counter()
    annotated = img_bgr.copy()

    for idx in np.array(indices).flatten():
        cls_id = int(class_ids[idx])
        score = float(max_scores[idx])
        label = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
        x1, y1, x2, y2 = boxes_xyxy[idx]

        counts[label] += 1
        color = ((cls_id * 53) % 200 + 40, (cls_id * 97) % 200 + 40, (cls_id * 151) % 200 + 40)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top_y = max(y1, th + 8)
        cv2.rectangle(annotated, (x1, top_y - th - 6), (x1 + tw + 6, top_y), color, -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 3, top_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    sorted_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    total_objects = sum(sorted_counts.values())
    return annotated, sorted_counts, total_objects


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/detect")
async def detect_objects(file: UploadFile = File(...)) -> Dict[str, Union[str, int, Dict[str, int]]]:
    if session is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    raw_bytes = await file.read()
    if len(raw_bytes) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image size must be 8 MB or less.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    max_dim = 1280
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    blob = preprocess(img_bgr)
    outputs = session.run(None, {input_name: blob})
    annotated_bgr, counts, total_objects = postprocess_and_draw(img_bgr, outputs[0])
    import os
    os.makedirs("output", exist_ok=True)
#   ok = cv2.imwrite("output/output.jpg", annotated_bgr)
    print("Test write:", cv2.imwrite("output/test_out.jpg", annotated_bgr))

    ok, enc_buf = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")

    b64_img = base64.b64encode(enc_buf.tobytes()).decode("utf-8")
    return {
        "image_base64": f"data:image/jpeg;base64,{b64_img}",
        "counts": counts,
        "total_objects": total_objects,
    }
