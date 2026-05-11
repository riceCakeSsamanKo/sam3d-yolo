import os, json
import numpy as np
import cv2
import torch
from glob import glob
import argparse
import sys
from pathlib import Path

try:
    import pyrootutils  # type: ignore

    root = pyrootutils.setup_root(
        search_from=__file__,
        indicator=[".git", "pyproject.toml", ".sl"],
        pythonpath=True,
        dotenv=True,
    )
except Exception:
    # Fallback when pyrootutils is not installed.
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    root = repo_root

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator

def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _normalize_mask(mask_arr):
    mask = to_np(mask_arr)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = np.asarray(mask)
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    else:
        if mask.max() <= 1:
            mask = (mask > 0).astype(np.uint8) * 255
    return mask


def save_person_outputs(out_dir, out_mask_dir, out_root, stem, pid, person_dict):
    kpt2d = to_np(person_dict["pred_keypoints_2d"]).astype(np.float32)  # (70,2)
    kpt3d = to_np(person_dict["pred_keypoints_3d"]).astype(np.float32)  # (70,3)

    bbox  = to_np(person_dict.get("bbox", np.full((4,), np.nan))).astype(np.float32)
    focal = float(to_np(person_dict.get("focal_length", np.nan)).reshape(-1)[0])
    cam_t = to_np(person_dict.get("pred_cam_t", np.full((3,), np.nan))).astype(np.float32)

    idx = np.arange(kpt3d.shape[0], dtype=np.int32).reshape(-1, 1)
    uvxyz = np.concatenate([idx, kpt2d, kpt3d], axis=1)  # idx,u,v,x,y,z

    csv_path = os.path.join(out_dir, f"{stem}_p{pid:02d}_keypoints.csv")
    np.savetxt(csv_path, uvxyz, delimiter=",", header="idx,u,v,x,y,z", comments="")

    npz_path = os.path.join(out_dir, f"{stem}_p{pid:02d}_keypoints.npz")
    np.savez_compressed(
        npz_path,
        pred_keypoints_2d=kpt2d,
        pred_keypoints_3d=kpt3d,
        bbox=bbox,
        focal_length=np.array([focal], dtype=np.float32),
        pred_cam_t=cam_t,
    )

    mask_rel_path = None
    if person_dict.get("mask", None) is not None:
        mask = _normalize_mask(person_dict["mask"])
        if mask.size > 0:
            mask_path = os.path.join(out_mask_dir, f"{stem}_p{pid:02d}_mask.png")
            cv2.imwrite(mask_path, mask)
            mask_rel_path = os.path.relpath(mask_path, out_root)

    return csv_path, npz_path, bbox, focal, cam_t, mask_rel_path

def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    out_kpt = os.path.join(args.output_folder, "keypoints")
    out_mask = os.path.join(args.output_folder, "masks")
    os.makedirs(out_kpt, exist_ok=True)
    os.makedirs(out_mask, exist_ok=True)

    # demo.py와 동일: args 또는 env var
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=mhr_path)

    human_detector, human_segmentor, fov_estimator = None, None, None
    if args.detector_name:
        from tools.build_detector import HumanDetector
        human_detector = HumanDetector(name=args.detector_name, device=device, path=detector_path)

    if (args.segmentor_name == "sam2" and len(segmentor_path)) or args.segmentor_name != "sam2":
        from tools.build_sam import HumanSegmentor
        human_segmentor = HumanSegmentor(name=args.segmentor_name, device=device, path=segmentor_path)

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

    exts = ["*.jpg","*.jpeg","*.png","*.webp","*.bmp"]
    images_list = sorted([p for e in exts for p in glob(os.path.join(args.image_folder, e))])

    summary = []
    for image_path in images_list:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        outs = estimator.process_one_image(image_path, bbox_thr=args.bbox_thresh, use_mask=args.use_mask)

        if args.keep_single_only and len(outs) != 1:
            print(f"[SKIP] {stem}: people={len(outs)}")
            continue

        meta = {"image": image_path, "stem": stem, "num_people": len(outs), "people": []}
        for pid, person in enumerate(outs):
            csv_path, npz_path, bbox, focal, cam_t, mask_rel_path = save_person_outputs(
                out_kpt, out_mask, args.output_folder, stem, pid, person
            )
            meta["people"].append({
                "person_id": pid,
                "bbox": bbox.astype(float).tolist(),
                "focal_length": float(focal),
                "pred_cam_t": cam_t.astype(float).tolist(),
                "csv": csv_path,
                "npz": npz_path,
                "mask": mask_rel_path,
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

    ap.add_argument("--detector_name", default="vitdet")
    ap.add_argument("--segmentor_name", default="sam2")
    ap.add_argument("--fov_name", default="moge2")

    ap.add_argument("--detector_path", default="")
    ap.add_argument("--segmentor_path", default="")
    ap.add_argument("--fov_path", default="")

    ap.add_argument("--bbox_thresh", type=float, default=0.8)
    ap.add_argument("--use_mask", action="store_true", default=False)
    ap.add_argument("--keep_single_only", action="store_true", default=False)
    args = ap.parse_args()
    main(args)
