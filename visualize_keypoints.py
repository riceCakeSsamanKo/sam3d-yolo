import os, glob
import numpy as np
import cv2

def imread_unicode(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img

def imwrite_unicode(path: str, img):
    ext = os.path.splitext(path)[1].lower()
    success, buf = cv2.imencode(ext if ext else ".png", img)
    if not success:
        raise RuntimeError("imencode failed")
    buf.tofile(path)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--keypoint_folder", required=True)  # joint_outputs/keypoints
    ap.add_argument("--out_folder", required=True)
    ap.add_argument("--radius", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_folder, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(args.keypoint_folder, "*_keypoints.csv")))
    if not csvs:
        print("[ERROR] no csv found in", args.keypoint_folder)
        return

    for csv_path in csvs:
        base = os.path.basename(csv_path).replace("_keypoints.csv", "")
        # base 예: basic_p00
        stem = base.rsplit("_p", 1)[0]  # 이미지 stem (basic)

        # 이미지 파일 찾기
        img_path = None
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".webp"]:
            cand = os.path.join(args.image_folder, stem + ext)
            if os.path.exists(cand):
                img_path = cand
                break
        if img_path is None:
            print("[SKIP] image not found for", stem, "csv:", csv_path)
            continue

        img = imread_unicode(img_path)
        if img is None:
            print("[SKIP] cannot read image:", img_path)
            continue

        # CSV: idx,u,v,x,y,z
        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        u = arr[:, 1]
        v = arr[:, 2]

        H, W = img.shape[:2]
        for i, (x, y) in enumerate(zip(u, v)):
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H:
                cv2.circle(img, (xi, yi), args.radius, (0, 255, 0), -1)
                # 번호까지 보고 싶으면 아래 줄 주석 해제
                # cv2.putText(img, str(i), (xi+3, yi-3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

        out_path = os.path.join(args.out_folder, base + "_overlay.png")
        imwrite_unicode(out_path, img)
        print("[OK]", out_path)

if __name__ == "__main__":
    main()
