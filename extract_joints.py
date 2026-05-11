# extract_joints.py
import os, glob, json
import numpy as np
import cv2
from notebook.utils import setup_sam_3d_body

def to_np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)

def save_person_outputs(out_dir, stem, pid, person_dict):
    """
    저장 포맷:
      - CSV: idx,u,v,x,y,z
      - NPZ: kpt2d, kpt3d, bbox, focal, cam_t (원본)
    """
    kpt2d = to_np(person_dict["pred_keypoints_2d"]).astype(np.float32)  # (70,2)
    kpt3d = to_np(person_dict["pred_keypoints_3d"]).astype(np.float32)  # (70,3)

    bbox  = to_np(person_dict.get("bbox", np.full((4,), np.nan))).astype(np.float32)
    focal = float(to_np(person_dict.get("focal_length", np.nan)).reshape(-1)[0])
    cam_t = to_np(person_dict.get("pred_cam_t", np.full((3,), np.nan))).astype(np.float32)

    # CSV 저장
    idx = np.arange(kpt3d.shape[0], dtype=np.int32).reshape(-1, 1)
    uvxyz = np.concatenate([idx, kpt2d, kpt3d], axis=1)  # (70, 1+2+3) = (70,6)
    csv_path = os.path.join(out_dir, f"{stem}_p{pid:02d}_keypoints.csv")
    np.savetxt(
        csv_path, uvxyz, delimiter=",",
        header="idx,u,v,x,y,z", comments=""
    )

    # NPZ 저장 (원본 보존용)
    npz_path = os.path.join(out_dir, f"{stem}_p{pid:02d}_keypoints.npz")
    np.savez_compressed(
        npz_path,
        pred_keypoints_2d=kpt2d,
        pred_keypoints_3d=kpt3d,
        bbox=bbox,
        focal_length=np.array([focal], dtype=np.float32),
        pred_cam_t=cam_t
    )

    return csv_path, npz_path

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--output_folder", required=True)
    ap.add_argument("--hf_repo_id", default="facebook/sam-3d-body-dinov3")
    ap.add_argument("--ext", default="jpg,jpeg,png,webp,bmp")
    args = ap.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    out_kpt = os.path.join(args.output_folder, "keypoints")
    os.makedirs(out_kpt, exist_ok=True)

    estimator = setup_sam_3d_body(hf_repo_id=args.hf_repo_id)

    exts = tuple(["." + e.strip().lower() for e in args.ext.split(",")])
    img_paths = []
    for p in sorted(glob.glob(os.path.join(args.image_folder, "*"))):
        if p.lower().endswith(exts):
            img_paths.append(p)

    summary = []
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[SKIP] cannot read: {img_path}")
            continue

        # 반드시 RGB로 넣기
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        outs = estimator.process_one_image(img_rgb)  # person list

        meta = {
            "image": img_path,
            "stem": stem,
            "num_people": len(outs),
            "people": []
        }

        for pid, person in enumerate(outs):
            bbox = to_np(person.get("bbox", np.full((4,), np.nan))).astype(float).tolist()
            focal = float(to_np(person.get("focal_length", np.nan)).reshape(-1)[0])
            cam_t = to_np(person.get("pred_cam_t", np.full((3,), np.nan))).astype(float).tolist()

            csv_path, npz_path = save_person_outputs(out_kpt, stem, pid, person)

            meta["people"].append({
                "person_id": pid,
                "bbox": bbox,
                "focal_length": focal,
                "pred_cam_t": cam_t,
                "csv": csv_path,
                "npz": npz_path
            })

        meta_path = os.path.join(args.output_folder, f"{stem}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        summary.append({"image": img_path, "num_people": len(outs), "meta": meta_path})
        print(f"[OK] {stem}: people={len(outs)} -> {meta_path}")

    with open(os.path.join(args.output_folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
