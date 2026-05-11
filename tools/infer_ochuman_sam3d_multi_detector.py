import argparse
import json
import os
import time
from collections import defaultdict
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pyrootutils
import torch
from PIL import Image

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
from tools.build_fov_estimator import FOVEstimator


COCO17_FROM_MHR70 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def load_coco_images(ann_file):
    with open(ann_file, "r") as f:
        ann = json.load(f)
    return ann["images"]


def load_image_id_map(ann_file):
    images = load_coco_images(ann_file)
    stem_to_image_id = {}
    for item in images:
        stem = os.path.splitext(os.path.basename(item["file_name"]))[0]
        stem_to_image_id[stem] = int(item["id"])
    return stem_to_image_id


def load_external_detections(det_json):
    with open(det_json, "r") as f:
        detections = json.load(f)

    per_image = defaultdict(list)
    for det in detections:
        bbox = det["bbox"]
        x, y, w, h = bbox
        per_image[int(det["image_id"])].append(
            {
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
                "score": float(det.get("score", 1.0)),
            }
        )

    for image_id in per_image:
        per_image[image_id].sort(
            key=lambda item: (
                item["bbox"][0],
                item["bbox"][1],
                item["bbox"][2],
                item["bbox"][3],
            )
        )
    return per_image


def load_vitdet(detector_path=""):
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import LazyConfig, instantiate

    cfg_path = Path(__file__).parent / "cascade_mask_rcnn_vitdet_h_75ep.py"
    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = (
        "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        if detector_path == ""
        else os.path.join(detector_path, "model_final_f05665.pkl")
    )
    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    detector = instantiate(detectron2_cfg.model)
    DetectionCheckpointer(detector).load(detectron2_cfg.train.init_checkpoint)
    detector.eval()
    return detector


def run_vitdet_with_scores(detector, img, det_cat_id=0, bbox_thr=0.8):
    import detectron2.data.transforms as T

    height, width = img.shape[:2]
    transforms = T.ResizeShortestEdge(short_edge_length=1024, max_size=1024)
    img_transformed = transforms(T.AugInput(img)).apply_image(img)
    img_transformed = torch.as_tensor(img_transformed.astype("float32").transpose(2, 0, 1))
    inputs = {"image": img_transformed, "height": height, "width": width}
    with torch.no_grad():
        det_out = detector([inputs])

    det_instances = det_out[0]["instances"]
    valid_idx = (det_instances.pred_classes == det_cat_id) & (det_instances.scores > bbox_thr)
    boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
    scores = det_instances.scores[valid_idx].cpu().numpy()
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    sorted_indices = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0]))
    return boxes[sorted_indices], scores[sorted_indices]


def load_sam3_detector():
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    detector = build_sam3_image_model()
    processor = Sam3Processor(detector)
    return detector, processor


def run_sam3_detector_with_scores(processor, img, bbox_thr=0.5, scale=1.2):
    rgb = img[:, :, ::-1].copy()
    pil_img = Image.fromarray(rgb.astype("uint8"), "RGB")
    inference_state = processor.set_image(pil_img)
    output = processor.set_text_prompt(state=inference_state, prompt="person")

    boxes = output["boxes"]
    scores = output["scores"]
    confident_idx = scores > bbox_thr
    boxes = boxes[confident_idx].cpu().numpy()
    scores = scores[confident_idx].cpu().numpy()

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    enlarged_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = (x2 - x1) * scale
        h = (y2 - y1) * scale
        enlarged_boxes.append(
            [
                max(cx - w / 2.0, 0.0),
                max(cy - h / 2.0, 0.0),
                cx + w / 2.0,
                cy + h / 2.0,
            ]
        )

    boxes = np.asarray(enlarged_boxes, dtype=np.float32)
    sorted_indices = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0]))
    return boxes[sorted_indices], scores[sorted_indices]


def load_images(image_folder, ann_file, max_images):
    image_infos = load_coco_images(ann_file)
    if max_images > 0:
        image_infos = image_infos[: max_images]
    return [os.path.join(image_folder, item["file_name"]) for item in image_infos]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--mhr-path", required=True)
    parser.add_argument("--results-out", required=True)
    parser.add_argument("--timing-out", default="")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bbox-thr", type=float, default=0.8)
    parser.add_argument("--detector-type", choices=["vitdet", "sam3", "external_json"], required=True)
    parser.add_argument("--detector-path", default="")
    parser.add_argument("--det-json", default="")
    parser.add_argument("--fov-name", default="moge2")
    parser.add_argument("--fov-path", default="")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--disable-empty-cache", action="store_true")
    parser.add_argument("--inference-type", choices=["full", "body", "hand"], default="full")
    parser.add_argument("--keypoint-only-fast-path", action="store_true")
    args = parser.parse_args()

    stem_to_image_id = load_image_id_map(args.ann_file)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.disable_empty_cache:
        torch.cuda.empty_cache = lambda: None

    model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=args.mhr_path)
    fov_estimator = (
        FOVEstimator(name=args.fov_name, device=device, path=args.fov_path) if args.fov_name else None
    )
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )

    external_dets = None
    detector = None
    processor = None
    if args.detector_type == "vitdet":
        detector = load_vitdet(args.detector_path).to(device)
    elif args.detector_type == "sam3":
        detector, processor = load_sam3_detector()
    else:
        if not args.det_json:
            raise ValueError("--det-json is required for detector-type=external_json")
        external_dets = load_external_detections(args.det_json)

    images = load_images(args.image_folder, args.ann_file, args.max_images)
    results = []
    processed = 0
    det_count = 0
    zero_det_images = 0
    detector_wall = 0.0
    pose_wall = 0.0
    total_start = time.perf_counter()

    for image_path in images:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        image_id = stem_to_image_id.get(stem)
        if image_id is None:
            continue

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            continue

        det_start = time.perf_counter()
        if args.detector_type == "vitdet":
            boxes, scores = run_vitdet_with_scores(detector, image_bgr, bbox_thr=args.bbox_thr)
        elif args.detector_type == "sam3":
            boxes, scores = run_sam3_detector_with_scores(processor, image_bgr, bbox_thr=args.bbox_thr)
        else:
            records = external_dets.get(int(image_id), [])
            boxes = np.asarray([item["bbox"] for item in records], dtype=np.float32)
            scores = np.asarray([item["score"] for item in records], dtype=np.float32)
            if len(records) == 0:
                boxes = np.zeros((0, 4), dtype=np.float32)
                scores = np.zeros((0,), dtype=np.float32)
        detector_wall += time.perf_counter() - det_start

        if len(boxes) == 0:
            zero_det_images += 1
            processed += 1
            if processed % args.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "processed_images": processed,
                            "predictions": len(results),
                            "detector_type": args.detector_type,
                            "zero_det_images": zero_det_images,
                        }
                    ),
                    flush=True,
                )
            continue

        pose_start = time.perf_counter()
        outputs = estimator.process_one_image(
            image_path,
            bboxes=boxes,
            use_mask=False,
            inference_type=args.inference_type,
            output_mode="keypoints" if args.keypoint_only_fast_path else "full",
        )
        pose_wall += time.perf_counter() - pose_start

        det_count += len(boxes)
        for output, score in zip(outputs, scores):
            keypoints_2d = np.asarray(output["pred_keypoints_2d"], dtype=np.float32)
            coco17 = keypoints_2d[COCO17_FROM_MHR70]
            coco17_with_vis = np.concatenate(
                [coco17, np.ones((len(COCO17_FROM_MHR70), 1), dtype=np.float32)],
                axis=1,
            ).reshape(-1).tolist()
            results.append(
                {
                    "image_id": int(image_id),
                    "category_id": 1,
                    "keypoints": coco17_with_vis,
                    "score": float(score),
                }
            )

        processed += 1
        if processed % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "processed_images": processed,
                        "predictions": len(results),
                        "detector_type": args.detector_type,
                        "zero_det_images": zero_det_images,
                    }
                ),
                flush=True,
            )

    total_wall = time.perf_counter() - total_start

    os.makedirs(os.path.dirname(args.results_out), exist_ok=True)
    with open(args.results_out, "w") as f:
        json.dump(results, f)

    timing = {
        "detector_type": args.detector_type,
        "inference_type": args.inference_type,
        "keypoint_only_fast_path": bool(args.keypoint_only_fast_path),
        "processed_images": processed,
        "predictions": len(results),
        "detections": int(det_count),
        "zero_det_images": int(zero_det_images),
        "detector_wall_sec": float(detector_wall),
        "pose_wall_sec": float(pose_wall),
        "total_wall_sec": float(total_wall),
        "sec_per_image": float(total_wall / processed) if processed else 0.0,
        "images_per_sec": float(processed / total_wall) if total_wall > 0 else 0.0,
        "sec_per_prediction": float(total_wall / len(results)) if results else 0.0,
    }
    if args.timing_out:
        with open(args.timing_out, "w") as f:
            json.dump(timing, f, indent=2)

    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
