import os, json
import numpy as np
import cv2
import torch
from glob import glob
import argparse
import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.vis_utils import visualize_sample_together


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def save_person_outputs(out_dir, stem, pid, person_dict):
    kpt2d = to_np(person_dict["pred_keypoints_2d"]).astype(np.float32)  # (70,2)
    kpt3d = to_np(person_dict["pred_keypoints_3d"]).astype(np.float32)  # (70,3)

    bbox  = to_np(person_dict.get("bbox", np.full((4,), np.nan))).astype(np.float32)
    focal = float(to_np(person_dict.get("focal_length", np.nan)).reshape(-1)[0])
    cam_t = to_np(person_dict.get("pred_cam_t", np.full((3,), np.nan))).astype(np.float32)

    idx = np.arange(kpt3d.shape[0], dtype=np.int32).reshape(-1, 1)
    uvxyz = np.concatenate([idx, kpt2d, kpt3d], axis=1)  # idx,u,v,x,y,z

    csv_path = os.path.join(out_dir, f"{stem}_p{pid:02d}_keypoints.csv")
    np.savetxt(
        csv_path,
        uvxyz,
        delimiter=",",
        header="idx,u,v,x,y,z",
        comments="",
        fmt=["%d", "%.3f", "%.3f", "%.6f", "%.6f", "%.6f"],
    )

    npz_path = os.path.join(out_dir, f"{stem}_p{pid:02d}_keypoints.npz")
    np.savez_compressed(
        npz_path,
        pred_keypoints_2d=kpt2d,
        pred_keypoints_3d=kpt3d,
        bbox=bbox,
        focal_length=np.array([focal], dtype=np.float32),
        pred_cam_t=cam_t,
    )
    return csv_path, npz_path, bbox, focal, cam_t


def clamp_xyxy(x1, y1, x2, y2, W, H):
    x1 = float(max(0, min(W - 1, x1)))
    y1 = float(max(0, min(H - 1, y1)))
    x2 = float(max(0, min(W - 1, x2)))
    y2 = float(max(0, min(H - 1, y2)))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return [x1, y1, x2, y2]


def bbox_from_keypoints(kpts, W, H, margin=20, min_size=32):
    """
    kpts: flat list [x,y,v] * N  (COCO style)
    v>0 인 점만 사용해 bbox 생성.
    반환: [x1,y1,x2,y2] or None
    """
    if kpts is None:
        return None
    kpts = np.asarray(kpts, dtype=np.float32).reshape(-1)
    if kpts.size < 3:
        return None
    pts = kpts.reshape(-1, 3)
    vis = pts[:, 2] > 0
    if vis.sum() < 2:
        return None

    xs = pts[vis, 0]
    ys = pts[vis, 1]

    x1 = float(xs.min()) - margin
    y1 = float(ys.min()) - margin
    x2 = float(xs.max()) + margin
    y2 = float(ys.max()) + margin

    # 최소 크기 보장 (너무 타이트하면 정규화 흔들림)
    if (x2 - x1) < min_size:
        cx = (x1 + x2) / 2.0
        x1 = cx - min_size / 2.0
        x2 = cx + min_size / 2.0
    if (y2 - y1) < min_size:
        cy = (y1 + y2) / 2.0
        y1 = cy - min_size / 2.0
        y2 = cy + min_size / 2.0

    return clamp_xyxy(x1, y1, x2, y2, W, H)


def bbox_xywh_to_xyxy(bb, W, H):
    """
    OCHuman bbox가 [x,y,w,h]일 때 fallback용 변환
    """
    b = np.asarray(bb, dtype=np.float32).reshape(-1)
    if b.size != 4:
        return None
    x, y, w, h = b.tolist()
    return clamp_xyxy(x, y, x + w, y + h, W, H)


def load_ochuman_gt(gt_json_path):
    """
    gt_map[stem] = {
      "W": width, "H": height,
      "anns": [ {"bbox":..., "keypoints":...}, ... ]
    }
    """
    with open(gt_json_path, "r") as f:
        data = json.load(f)

    gt_map = {}
    for item in data.get("images", []):
        fn = item.get("file_name", None)
        if not fn:
            continue
        stem = os.path.splitext(os.path.basename(fn))[0]
        W = int(item.get("width", 0))
        H = int(item.get("height", 0))
        anns = item.get("annotations", []) or []
        if len(anns) == 0:
            continue
        gt_map[stem] = {"W": W, "H": H, "anns": anns}
    return gt_map


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    out_kpt = os.path.join(args.output_folder, "keypoints")
    os.makedirs(out_kpt, exist_ok=True)

    out_vis2 = os.path.join(args.output_folder, "vis2")
    if args.save_vis2:
        os.makedirs(out_vis2, exist_ok=True)

    # assets
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=mhr_path)

    # detector/segmentor는 사용 안 함
    human_detector = None
    human_segmentor = None

    fov_estimator = None
    if args.fov_name:
        from tools.build_fov_estimator import FOVEstimator
        fov_estimator = FOVEstimator(name=args.fov_name, device=device, path=fov_path)

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=fov_estimator,
    )

    gt_map = load_ochuman_gt(args.gt_json)

    # images
    exts = ["*.jpg","*.jpeg","*.png","*.webp","*.bmp"]
    images_list = sorted([p for e in exts for p in glob(os.path.join(args.image_folder, e))])

    summary = []
    for image_path in images_list:
        stem = os.path.splitext(os.path.basename(image_path))[0]

        gt_entry = gt_map.get(stem, None)
        if gt_entry is None:
            if args.skip_if_no_gt:
                print(f"[SKIP] {stem}: no GT in json")
                continue
            else:
                outs = estimator.process_one_image(
                    image_path,
                    bbox_thr=args.bbox_thresh,
                    use_mask=False,
                    inference_type=args.inference_type,
                )
        else:
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                print(f"[SKIP] cannot read: {image_path}")
                continue

            H_img, W_img = img_bgr.shape[:2]
            W = gt_entry["W"] if gt_entry["W"] > 0 else W_img
            H = gt_entry["H"] if gt_entry["H"] > 0 else H_img

            boxes = []
            for ann in gt_entry["anns"]:
                kpts = ann.get("keypoints", None)
                bb = bbox_from_keypoints(
                    kpts,
                    W=W,
                    H=H,
                    margin=args.kpt_margin,
                    min_size=args.kpt_min_size,
                )
                if bb is None and args.fallback_to_bbox:
                    bb = bbox_xywh_to_xyxy(ann.get("bbox", None), W, H)
                if bb is not None:
                    boxes.append(bb)

            if len(boxes) == 0:
                print(f"[SKIP] {stem}: no valid boxes from GT keypoints")
                continue

            gt_boxes = np.asarray(boxes, dtype=np.float32)

            outs = estimator.process_one_image(
                image_path,
                bboxes=gt_boxes,
                use_mask=False,
                inference_type=args.inference_type,
            )

        if args.keep_single_only and len(outs) != 1:
            print(f"[SKIP] {stem}: people={len(outs)}")
            continue

        # vis2 저장
        if args.save_vis2:
            img_bgr = cv2.imread(image_path)
            if img_bgr is not None:
                rend_img = visualize_sample_together(img_bgr, outs, estimator.faces)
                vis2_path = os.path.join(out_vis2, f"{stem}.jpg")
                cv2.imwrite(vis2_path, rend_img.astype(np.uint8))

        # keypoints/meta 저장
        meta = {"image": image_path, "stem": stem, "num_people": len(outs), "people": []}
        for pid, person in enumerate(outs):
            csv_path, npz_path, bbox, focal, cam_t = save_person_outputs(out_kpt, stem, pid, person)
            meta["people"].append({
                "person_id": pid,
                "bbox": to_np(person.get("bbox", np.full((4,), np.nan))).astype(float).tolist(),
                "focal_length": float(focal),
                "pred_cam_t": to_np(person.get("pred_cam_t", np.full((3,), np.nan))).astype(float).tolist(),
                "csv": csv_path,
                "npz": npz_path,
            })

        meta_path = os.path.join(args.output_folder, f"{stem}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        summary.append({"image": image_path, "num_people": len(outs), "meta": meta_path})
        print(f"[OK] {stem}: people={len(outs)} -> {meta_path}")

    with open(os.path.join(args.output_folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--output_folder", required=True)
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--mhr_path", required=True)

    # GT
    ap.add_argument("--gt_json", required=True, help="Path to OCHuman-style GT json")
    ap.add_argument("--skip_if_no_gt", action="store_true", default=True)

    ap.add_argument("--kpt_margin", type=int, default=30, help="Padding (pixels) around visible GT keypoints")
    ap.add_argument("--kpt_min_size", type=int, default=64, help="Minimum bbox size to avoid over-tight crops")
    ap.add_argument("--fallback_to_bbox", action="store_true", default=True,
                    help="If keypoints missing/invalid, fall back to GT bbox(xywh)")

    # fov (optional)
    ap.add_argument("--fov_name", default="moge2")
    ap.add_argument("--fov_path", default="")

    ap.add_argument("--bbox_thresh", type=float, default=0.8)  # bboxes 주면 detector 안 타서 의미 거의 없음
    ap.add_argument("--keep_single_only", action="store_true", default=False)
    ap.add_argument("--inference_type", default="full", choices=["full", "body", "hand"])

    ap.add_argument("--save_vis2", action="store_true", default=True)

    args = ap.parse_args()
    main(args)
