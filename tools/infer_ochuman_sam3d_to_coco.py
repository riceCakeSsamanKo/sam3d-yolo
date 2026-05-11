import argparse
import json
import os
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pyrootutils
import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import LazyConfig, instantiate
import detectron2.data.transforms as T

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.build_fov_estimator import FOVEstimator
from tools.vis_utils import visualize_sample_together


COCO17_FROM_MHR70 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def load_image_id_map(ann_file):
    with open(ann_file, "r") as f:
        ann = json.load(f)
    stem_to_image_id = {}
    for item in ann["images"]:
        stem = os.path.splitext(os.path.basename(item["file_name"]))[0]
        stem_to_image_id[stem] = int(item["id"])
    return stem_to_image_id


def load_vitdet(detector_path=""):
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


def save_viz(viz_dir, stem, image_bgr, outputs, faces):
    rend = visualize_sample_together(image_bgr, outputs, faces)
    w = image_bgr.shape[1]
    if rend.shape[1] >= 2 * w:
        overlay = rend[:, w : 2 * w]
    else:
        part_w = rend.shape[1] // 4
        overlay = rend[:, part_w : 2 * part_w]
    cv2.imwrite(os.path.join(viz_dir, f"{stem}.jpg"), overlay.astype(np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--mhr-path", required=True)
    parser.add_argument("--results-out", required=True)
    parser.add_argument("--viz-dir", default="")
    parser.add_argument("--max-viz", type=int, default=200)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--disable-empty-cache", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bbox-thr", type=float, default=0.8)
    parser.add_argument("--detector-path", default="")
    parser.add_argument("--fov-name", default="moge2")
    parser.add_argument("--fov-path", default="")
    parser.add_argument("--progress-every", type=int, default=50)
    args = parser.parse_args()

    stem_to_image_id = load_image_id_map(args.ann_file)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.disable_empty_cache:
        # The upstream estimator clears the CUDA allocator before every image,
        # which is safe but adds significant overhead for large evaluation runs.
        torch.cuda.empty_cache = lambda: None

    model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=args.mhr_path)
    fov_estimator = FOVEstimator(name=args.fov_name, device=device, path=args.fov_path) if args.fov_name else None
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )

    detector = load_vitdet(args.detector_path).to(device)

    if args.viz_dir:
        os.makedirs(args.viz_dir, exist_ok=True)

    exts = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"]
    images = sorted([p for ext in exts for p in glob(os.path.join(args.image_folder, ext))])
    if args.max_images > 0:
        images = images[: args.max_images]

    results = []
    processed = 0
    viz_saved = 0
    for image_path in images:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        image_id = stem_to_image_id.get(stem)
        if image_id is None:
            continue

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            continue

        boxes, scores = run_vitdet_with_scores(detector, image_bgr, bbox_thr=args.bbox_thr)
        if len(boxes) == 0:
            processed += 1
            continue

        outputs = estimator.process_one_image(
            image_path,
            bboxes=boxes,
            use_mask=False,
            inference_type="full",
        )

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

        if args.viz_dir and (args.max_viz < 0 or viz_saved < args.max_viz):
            save_viz(args.viz_dir, stem, image_bgr, outputs, estimator.faces)
            viz_saved += 1

        processed += 1
        if processed % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "processed_images": processed,
                        "predictions": len(results),
                        "viz_saved": viz_saved,
                    }
                ),
                flush=True,
            )

    os.makedirs(os.path.dirname(args.results_out), exist_ok=True)
    with open(args.results_out, "w") as f:
        json.dump(results, f)

    print(
        json.dumps(
            {
                "processed_images": processed,
                "predictions": len(results),
                "viz_saved": viz_saved,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
