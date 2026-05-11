import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def load_coco_images(ann_file, max_images):
    with open(ann_file, "r") as f:
        ann = json.load(f)
    images = ann["images"]
    if max_images > 0:
        images = images[:max_images]
    return images


def clip_xyxy(box, width, height):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    return x1, y1, x2, y2


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description="Export YOLO person detections for OCHuman in COCO bbox format.")
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--timing-out", default="")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--no-class-filter", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    images = load_coco_images(args.ann_file, args.max_images)
    image_root = Path(args.image_root)

    model_load_start = time.perf_counter()
    model = YOLO(args.model_path)
    model_load_sec = time.perf_counter() - model_load_start

    results = []
    per_image_counts = []
    zero_det_images = 0
    processed = 0
    predictor_kwargs = {
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "device": args.device,
        "verbose": False,
        "half": bool(args.half),
    }
    if not args.no_class_filter:
        predictor_kwargs["classes"] = [args.class_id]

    loop_start = time.perf_counter()
    for image_info in images:
        image_path = image_root / image_info["file_name"]
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")

        height, width = img.shape[:2]
        cuda_sync()
        pred_start = time.perf_counter()
        prediction = model.predict(str(image_path), **predictor_kwargs)[0]
        cuda_sync()
        pred_sec = time.perf_counter() - pred_start

        boxes = prediction.boxes
        image_count = 0
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            scores = boxes.conf.detach().cpu().numpy()
            order = np.argsort(-scores, kind="stable")
            for idx in order:
                clipped = clip_xyxy(xyxy[idx], width, height)
                bbox = xyxy_to_xywh(clipped)
                if bbox[2] <= 0.0 or bbox[3] <= 0.0:
                    continue
                results.append(
                    {
                        "image_id": int(image_info["id"]),
                        "category_id": 1,
                        "bbox": bbox,
                        "score": float(scores[idx]),
                    }
                )
                image_count += 1

        if image_count == 0:
            zero_det_images += 1
        per_image_counts.append(image_count)
        processed += 1

        if args.progress_every > 0 and processed % args.progress_every == 0:
            elapsed = time.perf_counter() - loop_start
            print(
                json.dumps(
                    {
                        "processed_images": processed,
                        "detections": len(results),
                        "zero_det_images": zero_det_images,
                        "last_image_sec": pred_sec,
                        "sec_per_image": elapsed / processed,
                    }
                ),
                flush=True,
            )

    loop_wall_sec = time.perf_counter() - loop_start

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f)

    counts = np.asarray(per_image_counts, dtype=np.int64)
    timing = {
        "model_path": args.model_path,
        "images": int(processed),
        "detections": int(len(results)),
        "mean_dets_per_image": float(counts.mean()) if len(counts) else 0.0,
        "max_dets_in_image": int(counts.max()) if len(counts) else 0,
        "zero_det_images": int(zero_det_images),
        "imgsz": int(args.imgsz),
        "conf": float(args.conf),
        "iou": float(args.iou),
        "class_filter": None if args.no_class_filter else int(args.class_id),
        "half": bool(args.half),
        "model_load_sec": float(model_load_sec),
        "detector_wall_sec": float(loop_wall_sec),
        "sec_per_image": float(loop_wall_sec / processed) if processed else 0.0,
        "images_per_sec": float(processed / loop_wall_sec) if loop_wall_sec > 0 else 0.0,
    }

    if args.timing_out:
        os.makedirs(os.path.dirname(args.timing_out), exist_ok=True)
        with open(args.timing_out, "w") as f:
            json.dump(timing, f, indent=2)

    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
