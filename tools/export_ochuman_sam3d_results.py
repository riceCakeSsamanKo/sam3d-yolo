import argparse
import json
import os
from collections import defaultdict

import numpy as np


COCO17_FROM_MHR70 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def xywh_to_xyxy(bbox):
    x, y, w, h = bbox
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh(bbox):
    x1, y1, x2, y2 = bbox
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def bbox_iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def load_image_maps(ann_file):
    with open(ann_file, "r") as f:
        ann = json.load(f)
    image_id_to_name = {img["id"]: img["file_name"] for img in ann["images"]}
    stem_to_image_id = {
        os.path.splitext(os.path.basename(file_name))[0]: image_id
        for image_id, file_name in image_id_to_name.items()
    }
    return image_id_to_name, stem_to_image_id


def load_detector_results(detector_json):
    with open(detector_json, "r") as f:
        items = json.load(f)

    grouped = defaultdict(list)
    for item in items:
        grouped[item["image_id"]].append(
            {
                "bbox_xyxy": xywh_to_xyxy(item["bbox"]),
                "bbox_xywh": item["bbox"],
                "score": float(item["score"]),
            }
        )

    for image_id, dets in grouped.items():
        dets.sort(
            key=lambda d: (
                d["bbox_xyxy"][0],
                d["bbox_xyxy"][1],
                d["bbox_xyxy"][2],
                d["bbox_xyxy"][3],
            )
        )
    return grouped


def match_score(pred_bbox, detector_items, used):
    best_idx = -1
    best_iou = -1.0
    for idx, det in enumerate(detector_items):
        if idx in used:
            continue
        iou = bbox_iou(np.asarray(pred_bbox, dtype=np.float32), det["bbox_xyxy"])
        if iou > best_iou:
            best_iou = iou
            best_idx = idx
    if best_idx >= 0:
        used.add(best_idx)
        return detector_items[best_idx]["score"], best_iou
    return 1.0, 0.0


def load_meta_files(output_dir):
    meta_files = [
        os.path.join(output_dir, name)
        for name in os.listdir(output_dir)
        if name.endswith("_meta.json")
    ]
    meta_files.sort()
    return meta_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--detector-json", required=True)
    parser.add_argument("--results-out", required=True)
    parser.add_argument("--debug-out", default="")
    args = parser.parse_args()

    _, stem_to_image_id = load_image_maps(args.ann_file)
    detector_results = load_detector_results(args.detector_json)
    meta_files = load_meta_files(args.output_dir)

    results = []
    debug = []
    for meta_path in meta_files:
        with open(meta_path, "r") as f:
            meta = json.load(f)

        stem = meta["stem"]
        image_id = stem_to_image_id.get(stem)
        if image_id is None:
            continue

        det_items = detector_results.get(image_id, [])
        used = set()

        for person in meta["people"]:
            npz_path = person["npz"]
            arr = np.load(npz_path)
            keypoints_2d = arr["pred_keypoints_2d"]
            coco17 = keypoints_2d[COCO17_FROM_MHR70]
            coco17_with_vis = np.concatenate(
                [coco17, np.ones((len(COCO17_FROM_MHR70), 1), dtype=np.float32)],
                axis=1,
            ).reshape(-1).tolist()

            bbox_score, match_iou = match_score(person["bbox"], det_items, used)
            results.append(
                {
                    "image_id": int(image_id),
                    "category_id": 1,
                    "keypoints": coco17_with_vis,
                    "score": float(bbox_score),
                }
            )
            debug.append(
                {
                    "image_id": int(image_id),
                    "stem": stem,
                    "bbox": person["bbox"],
                    "matched_score": float(bbox_score),
                    "match_iou": float(match_iou),
                }
            )

    os.makedirs(os.path.dirname(args.results_out), exist_ok=True)
    with open(args.results_out, "w") as f:
        json.dump(results, f)

    if args.debug_out:
        with open(args.debug_out, "w") as f:
            json.dump(debug, f, indent=2)

    print(json.dumps({"images": len(meta_files), "predictions": len(results)}, indent=2))


if __name__ == "__main__":
    main()
