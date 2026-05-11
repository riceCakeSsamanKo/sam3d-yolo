from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrootutils
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
from tools.build_detector import load_detectron2_vitdet
from tools.build_fov_estimator import FOVEstimator


COCO17_FROM_MHR70 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
COCO17_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
MHR70_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_big_toe_tip",
    "left_small_toe_tip",
    "left_heel",
    "right_big_toe_tip",
    "right_small_toe_tip",
    "right_heel",
    "right_thumb_tip",
    "right_thumb_first_joint",
    "right_thumb_second_joint",
    "right_thumb_third_joint",
    "right_index_tip",
    "right_index_first_joint",
    "right_index_second_joint",
    "right_index_third_joint",
    "right_middle_tip",
    "right_middle_first_joint",
    "right_middle_second_joint",
    "right_middle_third_joint",
    "right_ring_tip",
    "right_ring_first_joint",
    "right_ring_second_joint",
    "right_ring_third_joint",
    "right_pinky_tip",
    "right_pinky_first_joint",
    "right_pinky_second_joint",
    "right_pinky_third_joint",
    "right_wrist",
    "left_thumb_tip",
    "left_thumb_first_joint",
    "left_thumb_second_joint",
    "left_thumb_third_joint",
    "left_index_tip",
    "left_index_first_joint",
    "left_index_second_joint",
    "left_index_third_joint",
    "left_middle_tip",
    "left_middle_first_joint",
    "left_middle_second_joint",
    "left_middle_third_joint",
    "left_ring_tip",
    "left_ring_first_joint",
    "left_ring_second_joint",
    "left_ring_third_joint",
    "left_pinky_tip",
    "left_pinky_first_joint",
    "left_pinky_second_joint",
    "left_pinky_third_joint",
    "left_wrist",
    "left_olecranon",
    "right_olecranon",
    "left_cubital_fossa",
    "right_cubital_fossa",
    "left_acromion",
    "right_acromion",
    "neck",
]
MEDIAPIPE33_KEYPOINT_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]
MEDIAPIPE33_FROM_MHR70 = [
    0,
    1,
    1,
    1,
    2,
    2,
    2,
    3,
    4,
    None,
    None,
    5,
    6,
    7,
    8,
    62,
    41,
    58,
    37,
    46,
    25,
    42,
    21,
    9,
    10,
    11,
    12,
    13,
    14,
    17,
    20,
    15,
    18,
]
COCO17_SKELETON = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
]
PERSON_COLORS = [
    (255, 99, 71),
    (60, 179, 113),
    (30, 144, 255),
    (255, 215, 0),
    (186, 85, 211),
    (0, 206, 209),
    (255, 140, 0),
    (220, 20, 60),
]
DEFAULT_CHECKPOINT = (
    "/home/mulsoap0504/sam-3d-body/checkpoints/sam-3d-body-vith/model.ckpt"
)
DEFAULT_MHR = (
    "/home/mulsoap0504/sam-3d-body/checkpoints/sam-3d-body-vith/assets/mhr_model.pt"
)
DEFAULT_YOLO_ROOT = str(Path(root) / "checkpoints" / "yolo")
YOLO_MODEL_PATHS = {
    "s": f"{DEFAULT_YOLO_ROOT}/yolo26s.pt",
    "m": f"{DEFAULT_YOLO_ROOT}/yolo26m.pt",
    "l": f"{DEFAULT_YOLO_ROOT}/yolo26l.pt",
    "x": f"{DEFAULT_YOLO_ROOT}/yolo26x.pt",
}
DEFAULT_YOLO_MODEL = os.getenv("SAM3D_YOLO_MODEL", "m").strip().lower()
if DEFAULT_YOLO_MODEL.startswith("yolo26") and len(DEFAULT_YOLO_MODEL) == 7:
    DEFAULT_YOLO_MODEL = DEFAULT_YOLO_MODEL[-1]
DEFAULT_YOLO = YOLO_MODEL_PATHS.get(DEFAULT_YOLO_MODEL, YOLO_MODEL_PATHS["m"])


@dataclass
class ServerSettings:
    checkpoint_path: str = os.getenv("SAM3D_CHECKPOINT_PATH", DEFAULT_CHECKPOINT)
    mhr_path: str = os.getenv("SAM3D_MHR_PATH", DEFAULT_MHR)
    detector_path: str = os.getenv("SAM3D_DETECTOR_PATH", "")
    device: str = os.getenv("SAM3D_DEVICE", "cuda:0")
    fov_name: str = os.getenv("SAM3D_FOV_NAME", "moge2")
    fov_path: str = os.getenv("SAM3D_FOV_PATH", "")
    bbox_thresh: float = float(os.getenv("SAM3D_BBOX_THRESH", "0.8"))
    inference_type: str = os.getenv("SAM3D_INFERENCE_TYPE", "body")
    disable_empty_cache: bool = os.getenv("SAM3D_DISABLE_EMPTY_CACHE", "1") == "1"
    max_upload_bytes: int = int(os.getenv("SAM3D_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    max_video_upload_bytes: int = int(
        os.getenv("SAM3D_MAX_VIDEO_UPLOAD_BYTES", str(200 * 1024 * 1024))
    )
    model_name: str = os.getenv("SAM3D_MODEL_NAME", "sam-3d-body-vith")
    detector_name: str = os.getenv("SAM3D_DETECTOR_NAME", "vitdet")
    output_root: str = os.getenv("SAM3D_OUTPUT_ROOT", "/tmp/sam3d_fastapi_outputs")
    yolo_model_path: str = os.getenv("SAM3D_YOLO_MODEL_PATH", DEFAULT_YOLO)
    yolo_imgsz: int = int(os.getenv("SAM3D_YOLO_IMGSZ", "640"))
    yolo_conf: float = float(os.getenv("SAM3D_YOLO_CONF", "0.25"))
    yolo_iou: float = float(os.getenv("SAM3D_YOLO_IOU", "0.7"))
    yolo_class_id: int = int(os.getenv("SAM3D_YOLO_CLASS_ID", "0"))
    yolo_half: bool = os.getenv("SAM3D_YOLO_HALF", "1") == "1"


@dataclass
class RuntimeState:
    settings: ServerSettings
    device: str
    estimator: SAM3DBodyEstimator
    detector: Any
    yolo_detectors: dict[str, Any]


def _validate_settings(settings: ServerSettings) -> None:
    if settings.detector_name not in {"vitdet", "yolo"}:
        raise ValueError("SAM3D_DETECTOR_NAME must be one of: vitdet, yolo.")
    if settings.inference_type not in {"full", "body", "hand"}:
        raise ValueError(
            f"Unsupported SAM3D_INFERENCE_TYPE={settings.inference_type}. "
            "Use one of: full, body, hand."
        )
    if not Path(settings.checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {settings.checkpoint_path}")
    if not Path(settings.mhr_path).exists():
        raise FileNotFoundError(f"MHR asset not found: {settings.mhr_path}")
    if settings.detector_name == "yolo":
        yolo_path = settings.detector_path or settings.yolo_model_path
        if not Path(yolo_path).exists():
            raise FileNotFoundError(f"YOLO checkpoint not found: {yolo_path}")
    Path(settings.output_root).mkdir(parents=True, exist_ok=True)


def _load_runtime(settings: ServerSettings) -> RuntimeState:
    _validate_settings(settings)

    if settings.disable_empty_cache:
        torch.cuda.empty_cache = lambda: None

    device = settings.device if torch.cuda.is_available() else "cpu"

    model, model_cfg = load_sam_3d_body(
        settings.checkpoint_path,
        device=device,
        mhr_path=settings.mhr_path,
    )

    fov_estimator = None
    if settings.fov_name:
        fov_estimator = FOVEstimator(
            name=settings.fov_name,
            device=device,
            path=settings.fov_path,
        )

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )

    if settings.detector_name == "vitdet":
        detector = load_detectron2_vitdet(settings.detector_path).to(device)
        detector.eval()
    else:
        from ultralytics import YOLO

        detector = YOLO(settings.detector_path or settings.yolo_model_path)

    yolo_detectors = {}
    if settings.detector_name == "yolo":
        yolo_path = str(Path(settings.detector_path or settings.yolo_model_path))
        yolo_detectors[yolo_path] = detector

    return RuntimeState(
        settings=settings,
        device=device,
        estimator=estimator,
        detector=detector,
        yolo_detectors=yolo_detectors,
    )


def _decode_image(image_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Unsupported or corrupted image file.") from exc
    return np.asarray(pil_img, dtype=np.uint8)


def _save_upload_to_path(upload_file: UploadFile, output_path: Path, max_bytes: int) -> int:
    total_bytes = 0
    with output_path.open("wb") as f:
        while True:
            chunk = upload_file.file.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload is too large. Max allowed is {max_bytes} bytes.",
                )
            f.write(chunk)
    return total_bytes


def _read_image_upload(upload_file: UploadFile, max_bytes: int) -> bytes:
    try:
        image_bytes = upload_file.file.read()
    finally:
        upload_file.file.close()

    filename = upload_file.filename or "unnamed image"
    if not image_bytes:
        raise HTTPException(status_code=400, detail=f"Empty upload: {filename}")
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Upload is too large: {filename}. "
                f"Max allowed is {max_bytes} bytes per image."
            ),
        )
    return image_bytes


def _run_vitdet_with_scores(
    detector: Any,
    img_bgr: np.ndarray,
    device: str,
    bbox_thr: float,
    det_cat_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    import detectron2.data.transforms as T

    height, width = img_bgr.shape[:2]
    transforms = T.ResizeShortestEdge(short_edge_length=1024, max_size=1024)
    img_transformed = transforms(T.AugInput(img_bgr)).apply_image(img_bgr)
    img_transformed = torch.as_tensor(
        img_transformed.astype("float32").transpose(2, 0, 1),
        device=device,
    )
    inputs = {"image": img_transformed, "height": height, "width": width}

    with torch.no_grad():
        det_out = detector([inputs])

    instances = det_out[0]["instances"]
    valid_idx = (instances.pred_classes == det_cat_id) & (instances.scores > bbox_thr)
    boxes = instances.pred_boxes.tensor[valid_idx].detach().cpu().numpy()
    scores = instances.scores[valid_idx].detach().cpu().numpy()

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    order = np.argsort(-scores, kind="stable")
    return boxes[order].astype(np.float32), scores[order].astype(np.float32)


def _normalize_yolo_model(yolo_model: str | None) -> str | None:
    if yolo_model is None or str(yolo_model).strip() == "":
        return None
    normalized = str(yolo_model).strip().lower()
    yolo_aliases = {f"yolo26{key}": key for key in YOLO_MODEL_PATHS}
    normalized = yolo_aliases.get(normalized, normalized)
    if normalized not in YOLO_MODEL_PATHS:
        raise HTTPException(
            status_code=400,
            detail="yolo_model must be one of: s, m, l, x.",
        )
    return normalized


def _get_yolo_detector(runtime: RuntimeState, yolo_model: str | None) -> tuple[Any, str | None]:
    variant = _normalize_yolo_model(yolo_model)
    if variant is None:
        return runtime.detector, None

    model_path = YOLO_MODEL_PATHS[variant]
    if not Path(model_path).exists():
        raise HTTPException(status_code=500, detail=f"YOLO checkpoint not found: {model_path}")

    if model_path not in runtime.yolo_detectors:
        from ultralytics import YOLO

        runtime.yolo_detectors[model_path] = YOLO(model_path)
    return runtime.yolo_detectors[model_path], variant


def _run_yolo_with_scores(
    detector: Any,
    img_bgr: np.ndarray,
    device: str,
    bbox_thr: float,
    imgsz: int,
    iou: float,
    class_id: int,
    half: bool,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = img_bgr.shape[:2]
    predict_kwargs: dict[str, Any] = {
        "imgsz": imgsz,
        "conf": bbox_thr,
        "iou": iou,
        "device": device,
        "verbose": False,
        "half": bool(half and str(device).startswith("cuda")),
    }
    if class_id >= 0:
        predict_kwargs["classes"] = [class_id]

    with torch.no_grad():
        prediction = detector.predict(img_bgr, **predict_kwargs)[0]

    pred_boxes = prediction.boxes
    if pred_boxes is None or len(pred_boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    boxes = pred_boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    scores = pred_boxes.conf.detach().cpu().numpy().astype(np.float32)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))

    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    scores = scores[valid]
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    order = np.argsort(-scores, kind="stable")
    return boxes[order], scores[order]


def _run_detector_with_scores(
    runtime: RuntimeState,
    img_bgr: np.ndarray,
    bbox_thr: float,
    yolo_model: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if runtime.settings.detector_name == "vitdet":
        return _run_vitdet_with_scores(
            runtime.detector,
            img_bgr,
            device=runtime.device,
            bbox_thr=bbox_thr,
        )
    if runtime.settings.detector_name == "yolo":
        detector, _ = _get_yolo_detector(runtime, yolo_model)
        return _run_yolo_with_scores(
            detector,
            img_bgr,
            device=runtime.device,
            bbox_thr=bbox_thr,
            imgsz=runtime.settings.yolo_imgsz,
            iou=runtime.settings.yolo_iou,
            class_id=runtime.settings.yolo_class_id,
            half=runtime.settings.yolo_half,
        )
    raise RuntimeError(f"Unsupported detector_name={runtime.settings.detector_name}")


def _resolve_bbox_thresh(settings: ServerSettings, bbox_thresh: float | None) -> float:
    if bbox_thresh is not None:
        return bbox_thresh
    if settings.detector_name == "yolo":
        return settings.yolo_conf
    return settings.bbox_thresh


def _round_nested_list(array: np.ndarray, digits: int = 2) -> list[Any]:
    rounded = np.round(np.asarray(array, dtype=np.float32), digits)
    return rounded.tolist()


def _select_keypoints_with_missing(
    keypoints: np.ndarray,
    indices: list[int | None],
) -> np.ndarray:
    keypoints = np.asarray(keypoints)
    missing = np.zeros(keypoints.shape[1:], dtype=keypoints.dtype)
    selected = [
        missing.copy() if source_idx is None else keypoints[source_idx]
        for source_idx in indices
    ]
    return np.stack(selected, axis=0)


def _select_keypoints(keypoints_2d: np.ndarray, keypoint_set: str) -> np.ndarray:
    if keypoint_set == "mhr70":
        return keypoints_2d
    if keypoint_set == "coco17":
        return keypoints_2d[COCO17_FROM_MHR70]
    if keypoint_set == "mediapipe33":
        return _select_keypoints_with_missing(keypoints_2d, MEDIAPIPE33_FROM_MHR70)
    raise HTTPException(
        status_code=400,
        detail="keypoint_set must be one of: mediapipe33, coco17, mhr70",
    )


def _keypoint_names(keypoint_set: str) -> list[str]:
    if keypoint_set == "mediapipe33":
        return MEDIAPIPE33_KEYPOINT_NAMES
    if keypoint_set == "coco17":
        return COCO17_KEYPOINT_NAMES
    if keypoint_set == "mhr70":
        return MHR70_KEYPOINT_NAMES
    raise HTTPException(
        status_code=400,
        detail="keypoint_set must be one of: mediapipe33, coco17, mhr70",
    )


def _keypoint_source_indices(keypoint_set: str) -> list[int | None]:
    if keypoint_set == "mediapipe33":
        return MEDIAPIPE33_FROM_MHR70
    if keypoint_set == "coco17":
        return COCO17_FROM_MHR70
    if keypoint_set == "mhr70":
        return list(range(len(MHR70_KEYPOINT_NAMES)))
    raise HTTPException(
        status_code=400,
        detail="keypoint_set must be one of: mediapipe33, coco17, mhr70",
    )


def _root_keypoint_indices(keypoint_set: str) -> list[int]:
    if keypoint_set == "mediapipe33":
        return [23, 24]
    if keypoint_set == "coco17":
        return [11, 12]
    if keypoint_set == "mhr70":
        return [9, 10]
    return []


def _safe_round(value: Any, digits: int) -> float:
    number = float(value)
    if not np.isfinite(number):
        return 0.0
    return round(number, digits)


def _clip_normalized(value: Any, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return _safe_round(np.clip(float(value) / float(denominator), 0.0, 1.0), 6)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _normalize_bbox_xyxy(bbox_xyxy: Any, width: int, height: int) -> dict[str, float]:
    bbox = np.asarray(bbox_xyxy, dtype=np.float32).reshape(-1)
    if bbox.size < 4:
        bbox = np.zeros((4,), dtype=np.float32)
    return {
        "x1": _clip_normalized(bbox[0], width),
        "y1": _clip_normalized(bbox[1], height),
        "x2": _clip_normalized(bbox[2], width),
        "y2": _clip_normalized(bbox[3], height),
    }


def _relative_depth_values(
    keypoints_3d: Any,
    keypoint_depth: Any,
    valid_mask: np.ndarray,
    keypoint_set: str,
) -> np.ndarray:
    n_keypoints = int(valid_mask.shape[0])
    z_raw = None

    if keypoint_depth is not None:
        depth = np.asarray(keypoint_depth, dtype=np.float32).reshape(-1)
        if depth.shape[0] == n_keypoints:
            z_raw = depth

    if z_raw is None and keypoints_3d is not None:
        keypoints_3d_arr = np.asarray(keypoints_3d, dtype=np.float32)
        if keypoints_3d_arr.ndim == 2 and keypoints_3d_arr.shape[0] == n_keypoints:
            z_raw = keypoints_3d_arr[:, 2]

    z_normalized = np.zeros((n_keypoints,), dtype=np.float32)
    if z_raw is None:
        return z_normalized

    finite_mask = valid_mask & np.isfinite(z_raw)
    if not np.any(finite_mask):
        return z_normalized

    root_indices = [
        idx
        for idx in _root_keypoint_indices(keypoint_set)
        if 0 <= idx < n_keypoints and finite_mask[idx]
    ]
    if root_indices:
        reference_depth = float(np.mean(z_raw[root_indices]))
    else:
        reference_depth = float(np.median(z_raw[finite_mask]))

    valid_depth = z_raw[finite_mask]
    depth_scale = float(np.max(valid_depth) - np.min(valid_depth))
    if depth_scale < 1e-6:
        depth_scale = 1.0

    z_normalized[finite_mask] = (z_raw[finite_mask] - reference_depth) / depth_scale
    return z_normalized


def _format_keypoint_objects(
    person: dict[str, Any],
    width: int,
    height: int,
    keypoint_set: str,
) -> list[dict[str, Any]]:
    names = _keypoint_names(keypoint_set)
    source_indices = _keypoint_source_indices(keypoint_set)
    keypoints_2d = np.asarray(person.get("keypoints_2d", []), dtype=np.float32)
    if keypoints_2d.ndim != 2 or keypoints_2d.shape[0] != len(names):
        keypoints_2d = np.zeros((len(names), 2), dtype=np.float32)

    valid_mask = np.zeros((len(names),), dtype=bool)
    for idx, point in enumerate(keypoints_2d):
        source_present = idx >= len(source_indices) or source_indices[idx] is not None
        x, y = float(point[0]), float(point[1])
        valid_mask[idx] = source_present and np.isfinite(x) and np.isfinite(y) and (x > 0 or y > 0)

    z_values = _relative_depth_values(
        keypoints_3d=person.get("keypoints_3d"),
        keypoint_depth=person.get("keypoint_depth"),
        valid_mask=valid_mask,
        keypoint_set=keypoint_set,
    )
    detection_score = float(person.get("detection_score", 0.0))

    keypoints = []
    for idx, name in enumerate(names):
        x, y = float(keypoints_2d[idx, 0]), float(keypoints_2d[idx, 1])
        in_frame = valid_mask[idx] and 0 <= x <= width and 0 <= y <= height
        keypoints.append(
            {
                "id": idx,
                "name": name,
                "x": _clip_normalized(x, width) if valid_mask[idx] else 0.0,
                "y": _clip_normalized(y, height) if valid_mask[idx] else 0.0,
                "z": _safe_round(z_values[idx], 6) if valid_mask[idx] else 0.0,
                "confidence": round(detection_score, 4) if valid_mask[idx] else 0.0,
                "visible": bool(in_frame),
            }
        )
    return keypoints


def _make_spec_image_result(
    people: list[dict[str, Any]],
    width: int,
    height: int,
    keypoint_set: str,
) -> dict[str, Any] | None:
    if not people:
        return None

    persons = [
        {
            "person_id": person["person_id"],
            "keypoints": _format_keypoint_objects(
                person,
                width=width,
                height=height,
                keypoint_set=keypoint_set,
            ),
            "bbox": _normalize_bbox_xyxy(person.get("bbox_xyxy"), width, height),
        }
        for person in people
    ]

    return {
        "person_count_detected": len(people),
        "selected_person_id": persons[0]["person_id"],
        "keypoint_format": keypoint_set,
        "source_keypoint_format": "mhr70",
        "z_definition": "person_relative_normalized_camera_depth",
        "persons": persons,
    }


def _run_single_image_inference(
    runtime: RuntimeState,
    image_rgb: np.ndarray,
    image_bgr: np.ndarray,
    bbox_thresh: float,
    keypoint_set: str,
    max_people: int,
    yolo_model: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float]:
    det_start = time.perf_counter()
    boxes, scores = _run_detector_with_scores(
        runtime,
        image_bgr,
        bbox_thr=bbox_thresh,
        yolo_model=yolo_model,
    )
    det_ms = (time.perf_counter() - det_start) * 1000.0

    if len(boxes) > max_people:
        boxes = boxes[:max_people]
        scores = scores[:max_people]

    pose_start = time.perf_counter()
    outputs = runtime.estimator.process_one_image(
        image_rgb,
        bboxes=boxes,
        use_mask=False,
        inference_type=runtime.settings.inference_type,
        output_mode="keypoints",
    )
    pose_ms = (time.perf_counter() - pose_start) * 1000.0

    people = []
    render_people = []
    for idx, (output, det_score) in enumerate(zip(outputs, scores), start=1):
        keypoints_2d = np.asarray(output["pred_keypoints_2d"], dtype=np.float32)
        keypoints_3d = None
        if "pred_keypoints_3d" in output:
            keypoints_3d = np.asarray(output["pred_keypoints_3d"], dtype=np.float32)
        keypoint_depth = None
        if "pred_keypoints_2d_depth" in output:
            keypoint_depth = np.asarray(output["pred_keypoints_2d_depth"], dtype=np.float32)
        selected_keypoints = _select_keypoints(keypoints_2d, keypoint_set)
        selected_keypoints_3d = (
            _select_keypoints(keypoints_3d, keypoint_set)
            if keypoints_3d is not None
            else None
        )
        selected_keypoint_depth = (
            _select_keypoints(keypoint_depth, keypoint_set)
            if keypoint_depth is not None
            else None
        )
        bbox_xyxy = np.asarray(output["bbox"], dtype=np.float32)
        person_result = {
            "person_id": idx,
            "bbox_xyxy": _round_nested_list(bbox_xyxy, digits=2),
            "detection_score": round(float(det_score), 4),
            "keypoints_2d": _round_nested_list(selected_keypoints, digits=2),
        }
        if selected_keypoints_3d is not None:
            person_result["keypoints_3d"] = _round_nested_list(selected_keypoints_3d, digits=6)
        if selected_keypoint_depth is not None:
            person_result["keypoint_depth"] = _round_nested_list(selected_keypoint_depth, digits=6)
        if "pred_cam_t" in output:
            person_result["camera_translation"] = _round_nested_list(
                np.asarray(output["pred_cam_t"], dtype=np.float32),
                digits=6,
            )
        if "focal_length" in output:
            person_result["focal_length"] = _safe_round(output["focal_length"], 6)
        people.append(person_result)
        render_people.append(
            {
                "person_id": idx,
                "bbox_xyxy": bbox_xyxy,
                "keypoints_2d": selected_keypoints,
            }
        )

    return people, render_people, det_ms, pose_ms


def _draw_people_overlay(frame_bgr: np.ndarray, render_people: list[dict[str, Any]]) -> np.ndarray:
    vis = frame_bgr.copy()

    for idx, person in enumerate(render_people):
        color = PERSON_COLORS[idx % len(PERSON_COLORS)]
        bbox = np.asarray(person["bbox_xyxy"], dtype=np.float32)
        x1, y1, x2, y2 = bbox.astype(int).tolist()
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            f"ID {person['person_id']}",
            (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

        keypoints = np.asarray(person["keypoints_2d"], dtype=np.float32)
        for x, y in keypoints:
            if x <= 0 or y <= 0:
                continue
            cv2.circle(vis, (int(round(x)), int(round(y))), 3, color, -1)

        if len(keypoints) == 17:
            for src, dst in COCO17_SKELETON:
                if (
                    keypoints[src, 0] > 0
                    and keypoints[src, 1] > 0
                    and keypoints[dst, 0] > 0
                    and keypoints[dst, 1] > 0
                ):
                    cv2.line(
                        vis,
                        (int(round(keypoints[src, 0])), int(round(keypoints[src, 1]))),
                        (int(round(keypoints[dst, 0])), int(round(keypoints[dst, 1]))),
                        color,
                        2,
                        cv2.LINE_AA,
                    )

    return vis


def _collect_image_uploads(file: list[UploadFile] | None) -> list[UploadFile]:
    uploads = file or []
    if not uploads:
        raise HTTPException(
            status_code=400,
            detail="Upload one or more images using repeated `file` multipart fields.",
        )
    return uploads


def _new_job_dir(output_root: Path) -> tuple[str, Path]:
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    job_dir = output_root / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    return job_id, job_dir


def _artifact_url(job_id: str, relative_path: str) -> str:
    return f"/artifacts/{job_id}/{relative_path}"


def _resolve_artifact_path(output_root: Path, job_id: str, relative_path: str) -> Path:
    candidate = (output_root / job_id / relative_path).resolve()
    job_root = (output_root / job_id).resolve()
    if not str(candidate).startswith(str(job_root) + os.sep) and candidate != job_root:
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return candidate


def create_app() -> FastAPI:
    settings = ServerSettings()
    app = FastAPI(
        title="SAM 3D Body Mobile Inference Server",
        version="0.2.0",
        description=(
            "FastAPI skeleton for mobile clients that send an image or video and receive "
            "2D keypoints from ViTDet + SAM 3D Body vith."
        ),
    )

    @app.on_event("startup")
    def startup_event() -> None:
        app.state.runtime = _load_runtime(settings)
        app.state.inference_lock = threading.Lock()
        app.state.output_root = Path(settings.output_root)

    @app.get("/")
    def index() -> dict[str, Any]:
        runtime: RuntimeState = app.state.runtime
        return {
            "message": "SAM 3D Body FastAPI server is running.",
            "model": runtime.settings.model_name,
            "detector": runtime.settings.detector_name,
            "device": runtime.device,
            "default_inference_type": runtime.settings.inference_type,
            "endpoints": {
                "health": "/healthz",
                "config": "/config",
                "infer_image": "/v1/infer/image",
                "infer_images": "/v1/infer/images",
                "infer_video": "/v1/infer/video",
                "artifacts": "/artifacts/{job_id}/{filename}",
                "docs": "/docs",
            },
        }

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        runtime: RuntimeState = app.state.runtime
        return {
            "status": "ok",
            "device": runtime.device,
            "cuda_available": torch.cuda.is_available(),
        }

    @app.get("/config")
    def config() -> dict[str, Any]:
        runtime: RuntimeState = app.state.runtime
        return asdict(runtime.settings) | {"loaded_device": runtime.device}

    @app.get("/artifacts/{job_id}/{relative_path:path}")
    def get_artifact(job_id: str, relative_path: str) -> FileResponse:
        artifact_path = _resolve_artifact_path(app.state.output_root, job_id, relative_path)
        return FileResponse(str(artifact_path), filename=artifact_path.name)

    @app.post("/v1/infer/image")
    def infer_image(
        image1: UploadFile = File(
            ...,
            description="Spec image1 file field.",
        ),
        image2: UploadFile | None = File(
            default=None,
            description="Optional second image file field from the POSE-0001 spec.",
        ),
        action_code: str | None = Form(
            default=None,
            description="Optional action code from the POSE-0001 spec.",
        ),
        side: str | None = Form(
            default=None,
            description="Optional measurement side: left or right.",
        ),
        request_id: str | None = Form(
            default=None,
            description="Optional client request UUID. A UUID is generated when omitted.",
        ),
        callback_url: str | None = Form(
            default=None,
            description="Accepted for spec compatibility; this endpoint returns synchronously.",
        ),
        bbox_thresh: float | None = Query(
            default=0.5,
            description="Override detector score threshold for this request.",
        ),
        keypoint_set: str = Query(
            default="mediapipe33",
            description="Return keypoints in `mediapipe33`, `coco17`, or `mhr70` layout.",
        ),
        max_people: int = Query(
            default=2,
            ge=1,
            le=100,
            description="Limit the number of person detections processed for this image.",
        ),
        yolo_model: str = Query(
            default="x",
            description="YOLO26 detector size for this request: s, m, l, or x.",
        ),
    ) -> dict[str, Any]:
        runtime: RuntimeState = app.state.runtime
        request_start = time.perf_counter()
        threshold = _resolve_bbox_thresh(runtime.settings, bbox_thresh)

        if side is not None and side not in {"left", "right"}:
            raise HTTPException(status_code=400, detail='side must be "left" or "right".')

        decoded_images: list[dict[str, Any]] = []
        for label, upload in [("image1", image1), ("image2", image2)]:
            if upload is None:
                continue
            image_bytes = _read_image_upload(upload, runtime.settings.max_upload_bytes)
            image_rgb = _decode_image(image_bytes)
            decoded_images.append(
                {
                    "label": label,
                    "filename": upload.filename,
                    "width": int(image_rgb.shape[1]),
                    "height": int(image_rgb.shape[0]),
                    "image_rgb": image_rgb,
                    "image_bgr": cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                }
            )

        image_outputs: dict[str, dict[str, Any]] = {}
        total_detection_ms = 0.0
        total_pose_ms = 0.0
        with app.state.inference_lock:
            for item in decoded_images:
                people, _, det_ms, pose_ms = _run_single_image_inference(
                    runtime=runtime,
                    image_rgb=item["image_rgb"],
                    image_bgr=item["image_bgr"],
                    bbox_thresh=threshold,
                    keypoint_set=keypoint_set,
                    max_people=max_people,
                    yolo_model=yolo_model,
                )
                total_detection_ms += det_ms
                total_pose_ms += pose_ms
                image_outputs[item["label"]] = {
                    "filename": item["filename"],
                    "width": item["width"],
                    "height": item["height"],
                    "people_count": len(people),
                    "people": people,
                    "result": _make_spec_image_result(
                        people,
                        width=item["width"],
                        height=item["height"],
                        keypoint_set=keypoint_set,
                    ),
                    "timing_ms": {
                        "detection": round(det_ms, 2),
                        "pose": round(pose_ms, 2),
                        "total": round(det_ms + pose_ms, 2),
                    },
                }

        inference_ms = total_detection_ms + total_pose_ms
        total_ms = (time.perf_counter() - request_start) * 1000.0
        image1_result = image_outputs.get("image1", {}).get("result")
        image2_result = image_outputs.get("image2", {}).get("result")
        missing_labels = [
            label
            for label in ("image1", "image2")
            if label in image_outputs and image_outputs[label]["result"] is None
        ]
        success = len(missing_labels) == 0
        if success:
            error = None
        else:
            failed_label = missing_labels[0]
            error = {
                "code": "NO_PERSON_DETECTED",
                "message": f"{failed_label}에서 사람이 검출되지 않았습니다.",
            }

        response = {
            "request_id": request_id or str(uuid.uuid4()),
            "action_code": action_code,
            "side": side,
            "status": "SUCCESS" if success else "FAILED",
            "processed_at": _utc_now_iso(),
            "result": None,
            "image1_result": image1_result if success else None,
            "image2_result": image2_result if (success and "image2" in image_outputs) else None,
            "error": error,
            "keypoint_set": keypoint_set,
            "images": {
                label: {
                    "filename": payload["filename"],
                    "width": payload["width"],
                    "height": payload["height"],
                    "people_count": payload["people_count"],
                    "timing_ms": payload["timing_ms"],
                }
                for label, payload in image_outputs.items()
            },
            "timing_ms": {
                "detection": round(total_detection_ms, 2),
                "pose": round(total_pose_ms, 2),
                "inference_total": round(inference_ms, 2),
                "request_total": round(total_ms, 2),
            },
        }
        if "image2" not in image_outputs:
            response["image_result"] = image1_result if success else None
        if callback_url:
            response["callback_url"] = callback_url
        return response

    @app.post(
        "/v1/infer/images",
        response_class=FileResponse,
        responses={200: {"content": {"application/zip": {}}}},
    )
    def infer_images(
        file: list[UploadFile] | None = File(
            default=None,
            description="One or more image files. Repeat this field to upload a list.",
        ),
        bbox_thresh: float | None = Query(
            default=None,
            description="Override detector score threshold for this request.",
        ),
        keypoint_set: str = Query(
            default="coco17",
            description="Return keypoints in `coco17` or `mhr70` layout.",
        ),
        max_people: int = Query(
            default=20,
            ge=1,
            le=100,
            description="Limit the number of person detections processed per image.",
        ),
        yolo_model: str = Query(
            default="m",
            description="YOLO26 detector size for this request: s, m, l, or x.",
        ),
        render_overlay: bool = Query(
            default=True,
            description="Whether to include overlay PNG files with keypoints in the returned zip.",
        ),
    ) -> FileResponse:
        runtime: RuntimeState = app.state.runtime
        output_root: Path = app.state.output_root
        request_start = time.perf_counter()
        threshold = _resolve_bbox_thresh(runtime.settings, bbox_thresh)
        uploads = _collect_image_uploads(file)
        job_id, job_dir = _new_job_dir(output_root)

        decoded_images: list[dict[str, Any]] = []
        total_upload_bytes = 0
        for upload in uploads:
            image_bytes = _read_image_upload(upload, runtime.settings.max_upload_bytes)
            image_rgb = _decode_image(image_bytes)
            decoded_images.append(
                {
                    "filename": upload.filename,
                    "upload_bytes": len(image_bytes),
                    "image_rgb": image_rgb,
                    "image_bgr": cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                }
            )
            total_upload_bytes += len(image_bytes)

        image_results: list[dict[str, Any]] = []
        total_detection_ms = 0.0
        total_pose_ms = 0.0
        with app.state.inference_lock:
            for image_index, item in enumerate(decoded_images):
                image_rgb = item["image_rgb"]
                image_bgr = item["image_bgr"]
                people, render_people, det_ms, pose_ms = _run_single_image_inference(
                    runtime=runtime,
                    image_rgb=image_rgb,
                    image_bgr=image_bgr,
                    bbox_thresh=threshold,
                    keypoint_set=keypoint_set,
                    max_people=max_people,
                    yolo_model=yolo_model,
                )

                overlay_filename = None
                if render_overlay:
                    overlay_filename = f"overlay_{image_index:03d}.png"
                    overlay_path = job_dir / overlay_filename
                    overlay_bgr = _draw_people_overlay(image_bgr, render_people)
                    if not cv2.imwrite(str(overlay_path), overlay_bgr):
                        raise HTTPException(
                            status_code=500,
                            detail=f"Failed to save overlay image: {overlay_filename}",
                        )

                total_detection_ms += det_ms
                total_pose_ms += pose_ms
                image_results.append(
                    {
                        "image_index": image_index,
                        "filename": item["filename"],
                        "upload_bytes": item["upload_bytes"],
                        "width": int(image_rgb.shape[1]),
                        "height": int(image_rgb.shape[0]),
                        "people_count": len(people),
                        "people": people,
                        "artifacts": {
                            "overlay_image": overlay_filename,
                        },
                        "timing_ms": {
                            "detection": round(det_ms, 2),
                            "pose": round(pose_ms, 2),
                            "total": round(det_ms + pose_ms, 2),
                        },
                    }
                )

        inference_ms = total_detection_ms + total_pose_ms
        total_ms = (time.perf_counter() - request_start) * 1000.0
        results_payload = {
            "job_id": job_id,
            "model": runtime.settings.model_name,
            "detector": runtime.settings.detector_name,
            "yolo_model": _normalize_yolo_model(yolo_model) if runtime.settings.detector_name == "yolo" else None,
            "device": runtime.device,
            "inference_type": runtime.settings.inference_type,
            "keypoint_set": keypoint_set,
            "inference_time_ms": round(inference_ms, 2),
            "inference_time_sec": round(inference_ms / 1000.0, 4),
            "image_count": len(image_results),
            "upload_bytes": total_upload_bytes,
            "people_total": int(sum(item["people_count"] for item in image_results)),
            "images": image_results,
            "timing_ms": {
                "detection": round(total_detection_ms, 2),
                "pose": round(total_pose_ms, 2),
                "inference_total": round(inference_ms, 2),
                "request_total": round(total_ms, 2),
                "total": round(total_ms, 2),
            },
        }
        summary_payload = {
            "job_id": job_id,
            "model": runtime.settings.model_name,
            "detector": runtime.settings.detector_name,
            "yolo_model": _normalize_yolo_model(yolo_model) if runtime.settings.detector_name == "yolo" else None,
            "device": runtime.device,
            "inference_type": runtime.settings.inference_type,
            "keypoint_set": keypoint_set,
            "inference_time_ms": round(inference_ms, 2),
            "inference_time_sec": round(inference_ms / 1000.0, 4),
            "image_count": len(image_results),
            "people_total": results_payload["people_total"],
            "timing_ms": results_payload["timing_ms"],
        }

        results_path = job_dir / "results.json"
        summary_path = job_dir / "summary.json"
        results_path.write_text(json.dumps(results_payload, indent=2))
        summary_path.write_text(json.dumps(summary_payload, indent=2))

        zip_path = job_dir / "result.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("results.json", results_path.read_bytes())
            archive.writestr("summary.json", summary_path.read_bytes())
            if render_overlay:
                for image_result in image_results:
                    overlay_filename = image_result["artifacts"]["overlay_image"]
                    if overlay_filename:
                        archive.writestr(
                            Path(overlay_filename).name,
                            (job_dir / overlay_filename).read_bytes(),
                        )

        response_headers = {
            "X-SAM3D-Job-Id": job_id,
            "X-SAM3D-Image-Count": str(len(image_results)),
            "X-SAM3D-People-Total": str(results_payload["people_total"]),
            "X-SAM3D-Inference-Time-Ms": str(results_payload["inference_time_ms"]),
        }
        return FileResponse(
            str(zip_path),
            media_type="application/zip",
            filename=zip_path.name,
            headers=response_headers,
        )

    @app.post(
        "/v1/infer/video",
        response_class=FileResponse,
        responses={200: {"content": {"video/mp4": {}}}},
    )
    def infer_video(
        file: UploadFile = File(...),
        bbox_thresh: float | None = Query(
            default=None,
            description="Override detector score threshold for this request.",
        ),
        keypoint_set: str = Query(
            default="coco17",
            description="Return keypoints in `coco17` or `mhr70` layout.",
        ),
        max_people: int = Query(
            default=20,
            ge=1,
            le=100,
            description="Limit the number of person detections processed per frame.",
        ),
        yolo_model: str = Query(
            default="m",
            description="YOLO26 detector size for this request: s, m, l, or x.",
        ),
        sample_fps: float | None = Query(
            default=None,
            gt=0,
            description="Optional target FPS for sampled frames.",
        ),
        max_frames: int = Query(
            default=0,
            ge=0,
            le=20000,
            description="Maximum number of sampled frames to process. 0 means all frames with no limit.",
        ),
        render_overlay: bool = Query(
            default=True,
            description="Whether to return an overlay mp4 with keypoints. When false, the uploaded video is returned after inference.",
        ),
    ) -> FileResponse:
        runtime: RuntimeState = app.state.runtime
        output_root: Path = app.state.output_root
        request_start = time.perf_counter()
        threshold = _resolve_bbox_thresh(runtime.settings, bbox_thresh)

        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        job_id, job_dir = _new_job_dir(output_root)
        input_path = job_dir / f"input{suffix}"
        try:
            upload_size = _save_upload_to_path(
                file,
                input_path,
                runtime.settings.max_video_upload_bytes,
            )
        finally:
            file.file.close()

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unsupported or corrupted video file.")

        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if source_fps <= 0:
            source_fps = 25.0
        source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        if width <= 0 or height <= 0:
            cap.release()
            raise HTTPException(status_code=400, detail="Could not read video resolution.")

        frame_stride = 1
        output_fps = source_fps
        if sample_fps is not None:
            output_fps = min(sample_fps, source_fps)
            frame_stride = max(int(round(source_fps / output_fps)), 1)

        overlay_path = job_dir / "overlay.mp4"
        writer = None
        if render_overlay:
            writer = cv2.VideoWriter(
                str(overlay_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                output_fps,
                (width, height),
            )
            if not writer.isOpened():
                cap.release()
                raise HTTPException(status_code=500, detail="Failed to create overlay video.")

        frame_results: list[dict[str, Any]] = []
        processed_frames = 0
        total_detection_ms = 0.0
        total_pose_ms = 0.0
        raw_frame_idx = -1

        try:
            with app.state.inference_lock:
                while max_frames <= 0 or processed_frames < max_frames:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    raw_frame_idx += 1

                    if raw_frame_idx % frame_stride != 0:
                        continue

                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    people, render_people, det_ms, pose_ms = _run_single_image_inference(
                        runtime=runtime,
                        image_rgb=frame_rgb,
                        image_bgr=frame_bgr,
                        bbox_thresh=threshold,
                        keypoint_set=keypoint_set,
                        max_people=max_people,
                        yolo_model=yolo_model,
                    )

                    processed_frames += 1
                    total_detection_ms += det_ms
                    total_pose_ms += pose_ms

                    if writer is not None:
                        writer.write(_draw_people_overlay(frame_bgr, render_people))

                    frame_results.append(
                        {
                            "frame_index": raw_frame_idx,
                            "sample_index": processed_frames - 1,
                            "timestamp_ms": round(raw_frame_idx / source_fps * 1000.0, 2),
                            "people_count": len(people),
                            "people": people,
                            "timing_ms": {
                                "detection": round(det_ms, 2),
                                "pose": round(pose_ms, 2),
                                "total": round(det_ms + pose_ms, 2),
                            },
                        }
                    )
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        results_path = job_dir / "results.json"
        summary_path = job_dir / "summary.json"

        inference_ms = total_detection_ms + total_pose_ms
        total_ms = (time.perf_counter() - request_start) * 1000.0

        results_payload = {
            "job_id": job_id,
            "model": runtime.settings.model_name,
            "detector": runtime.settings.detector_name,
            "yolo_model": _normalize_yolo_model(yolo_model) if runtime.settings.detector_name == "yolo" else None,
            "device": runtime.device,
            "inference_type": runtime.settings.inference_type,
            "keypoint_set": keypoint_set,
            "inference_time_ms": round(inference_ms, 2),
            "inference_time_sec": round(inference_ms / 1000.0, 4),
            "source_video": {
                "filename": file.filename,
                "upload_bytes": upload_size,
                "width": width,
                "height": height,
                "source_fps": round(source_fps, 3),
                "source_frame_count": source_frame_count,
            },
            "sampling": {
                "sample_fps": round(output_fps, 3),
                "frame_stride": frame_stride,
                "max_frames": max_frames,
                "all_frames": max_frames <= 0 and frame_stride == 1,
            },
            "timing_ms": {
                "detection_total": round(total_detection_ms, 2),
                "pose_total": round(total_pose_ms, 2),
                "inference_total": round(inference_ms, 2),
                "request_total": round(total_ms, 2),
            },
            "frames": frame_results,
        }
        results_path.write_text(json.dumps(results_payload, indent=2))

        total_ms = (time.perf_counter() - request_start) * 1000.0
        summary_payload = {
            "job_id": job_id,
            "model": runtime.settings.model_name,
            "detector": runtime.settings.detector_name,
            "yolo_model": _normalize_yolo_model(yolo_model) if runtime.settings.detector_name == "yolo" else None,
            "device": runtime.device,
            "inference_type": runtime.settings.inference_type,
            "keypoint_set": keypoint_set,
            "inference_time_ms": round(inference_ms, 2),
            "inference_time_sec": round(inference_ms / 1000.0, 4),
            "frames_processed": processed_frames,
            "people_total": int(sum(item["people_count"] for item in frame_results)),
            "timing_ms": {
                "detection_total": round(total_detection_ms, 2),
                "pose_total": round(total_pose_ms, 2),
                "inference_total": round(inference_ms, 2),
                "request_total": round(total_ms, 2),
            },
            "artifacts": {
                "results_json": _artifact_url(job_id, "results.json"),
                "summary_json": _artifact_url(job_id, "summary.json"),
                "overlay_video": _artifact_url(job_id, "overlay.mp4") if render_overlay else None,
                "input_video": _artifact_url(job_id, input_path.name),
            },
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2))

        response_video_path = overlay_path if render_overlay else input_path
        response_headers = {
            "X-SAM3D-Job-Id": job_id,
            "X-SAM3D-Frames-Processed": str(processed_frames),
            "X-SAM3D-People-Total": str(summary_payload["people_total"]),
            "X-SAM3D-Inference-Time-Ms": str(summary_payload["inference_time_ms"]),
        }
        return FileResponse(
            str(response_video_path),
            media_type="video/mp4" if render_overlay else None,
            filename=response_video_path.name,
            headers=response_headers,
        )

    return app


app = create_app()
