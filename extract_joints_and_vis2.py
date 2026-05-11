# export_keypoints_with_vis2.py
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
    return csv_path, npz_path, bbox, focal, cam_t


def save_vis2(out_vis, stem, image_path, img_bgr, outs, estimator):
    """
    demo.py의 visualize_sample_together 결과(4분할)에서
    '2번째 패널(키포인트 overlay)'만 crop 해서 저장.
    """
    try:
        rend = visualize_sample_together(img_bgr, outs, estimator.faces) 

        h, w = img_bgr.shape[:2]
        if rend.shape[1] >= 2 * w:
            second = rend[:, w:2 * w]
        else:
            part_w = rend.shape[1] // 4
            second = rend[:, part_w:2 * part_w]

        out_path = os.path.join(out_vis, f"{stem}_vis2.jpg")
        cv2.imwrite(out_path, second.astype(np.uint8))
        return out_path
    except Exception as e:
        print(f"[VIS2-SKIP] {stem}: {e}")
        return None


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)

    out_kpt = os.path.join(args.output_folder, "keypoints")
    os.makedirs(out_kpt, exist_ok=True)

    # vis2 저장 폴더
    out_vis = os.path.join(args.output_folder, "viz")
    os.makedirs(out_vis, exist_ok=True)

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
        outs = estimator.process_one_image(
            image_path,
            bbox_thr=args.bbox_thresh,
            use_mask=args.use_mask
        )

        if args.keep_single_only and len(outs) != 1:
            print(f"[SKIP] {stem}: people={len(outs)}")
            continue

        img_bgr = cv2.imread(image_path)
        vis2_path = None
        if img_bgr is not None:
            vis2_path = save_vis2(out_vis, stem, image_path, img_bgr, outs, estimator)

        meta = {
            "image": image_path,
            "stem": stem,
            "num_people": len(outs),
            "vis2": vis2_path,  
            "people": []
        }

        # outs 얻은 직후
        print(f"\n[{stem}] num_people={len(outs)}")
        cand_keys = ["bbox_score", "score", "det_score", "confidence", "bbox_conf"]

        for pid, person in enumerate(outs):
            bbox = to_np(person.get("bbox", np.full((4,), np.nan))).astype(float).tolist()

            s = None
            for k in cand_keys:
                if k in person:
                    s = float(to_np(person[k]).reshape(-1)[0])
                    break

            print(f"  p{pid:02d} score={s} bbox={bbox}")


        for pid, person in enumerate(outs):
            csv_path, npz_path, bbox, focal, cam_t = save_person_outputs(out_kpt, stem, pid, person)
            meta["people"].append({
                "person_id": pid,
                "bbox": bbox.astype(float).tolist(),
                "focal_length": float(focal),
                "pred_cam_t": cam_t.astype(float).tolist(),
                "csv": csv_path,
                "npz": npz_path,
            })

        meta_path = os.path.join(args.output_folder, f"{stem}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        summary.append({
            "image": image_path,
            "num_people": len(outs),
            "meta": meta_path,
            "vis2": vis2_path  
        })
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