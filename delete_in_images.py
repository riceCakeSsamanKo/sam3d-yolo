#!/usr/bin/env python3
# delete_in_images_unique.py

import os
import re
import glob
import argparse


DEFAULT_LIST = """
12,41,139,249(애),250,344,456,523(애),565,662,671,750(애),873,1035(애),1074(애),1120,1199(애),1225(애),
1483,1486,1490,1501,1505(애),1572,1960(애),2066,2161,2176(애),2425,2486,2490,2559,2589,2728,2840,
2946,2947,2948,3080,3227,3319,3635,3683,,3717,3760,3801,3819,3830(애),3853,3902,3915,3918,3949
"""


def parse_ids(text: str):
    nums = re.findall(r"\d+", text)
    return sorted({int(x) for x in nums})


def stem_candidates(n: int):
    s = str(n)
    cands = {s}
    for w in (5, 6, 7, 8):
        cands.add(s.zfill(w))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Folder that directly contains images.")
    ap.add_argument("--ids", default=DEFAULT_LIST)
    ap.add_argument("--ext", default="jpg,jpeg,png,webp,bmp,gif,tiff",
                    help="Extensions to consider (comma-separated, no dots).")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    in_dir = args.in_dir
    if not os.path.isdir(in_dir):
        raise SystemExit(f"[ERROR] in_dir not found: {in_dir}")

    ids = parse_ids(args.ids)
    if not ids:
        print("[WARN] No ids parsed. Nothing to do.")
        return

    allowed_exts = {e.strip().lower() for e in args.ext.split(",") if e.strip()}

    # 1) 수집: 삭제할 파일들을 set으로 모아 중복 제거
    targets = set()
    for n in ids:
        for stem in stem_candidates(n):
            # 어떤 확장자든 stem.* 찾기
            for p in glob.glob(os.path.join(in_dir, f"{stem}.*")):
                ext = os.path.splitext(p)[1].lower().lstrip(".")
                if ext in allowed_exts:
                    targets.add(os.path.abspath(p))

    if not targets:
        print("[INFO] No matching files found.")
        return

    # 2) 실행: 한 번씩만 삭제/출력
    deleted = 0
    for p in sorted(targets):
        if args.dry_run:
            print(f"[DRY] rm {p}")
        else:
            os.remove(p)
            print(f"[OK]  rm {p}")
        deleted += 1

    print(f"[DONE] matched={len(targets)} deleted={deleted} dry_run={args.dry_run}")


if __name__ == "__main__":
    main()
