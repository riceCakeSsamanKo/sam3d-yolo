#!/usr/bin/env python3
# delete_selected_outputs.py

import os
import re
import json
import glob
import argparse


DEFAULT_LIST = """
12,41,139,249,250,344,456,523,565,662,671,750,873,1035,1074,1120,1199,1225,
1483,1486,1490,1501,1505,1572,1960,2066,2161,2176,2425,2486,2490,2559,2589,2728,2840,
2946,2947,2948,3080,3227,3319,3635,3683,3717,3760,3801,3819,3830,3853,3902,3915,3918,3949
"""


def parse_ids(text: str):
    """Extract integers from a messy comma-separated string."""
    nums = re.findall(r"\d+", text)
    return sorted({int(x) for x in nums})


def stem_candidates(n: int):
    """
    Generate possible stems:
    - raw: "249"
    - common paddings: 5, 6, 7 digits (handles various datasets)
    """
    s = str(n)
    cands = {s}
    for w in (5, 6, 7, 8):
        cands.add(s.zfill(w))
    return cands


def rm(path: str, dry_run: bool):
    if os.path.exists(path):
        if dry_run:
            print(f"[DRY] rm {path}")
        else:
            os.remove(path)
            print(f"[OK]  rm {path}")
        return True
    return False


def rm_glob(pattern: str, dry_run: bool):
    hit = False
    for p in glob.glob(pattern):
        hit |= rm(p, dry_run)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_folder", required=True, help="Your output folder that contains keypoints/, viz/, summary.json, *_meta.json")
    ap.add_argument("--ids", default=DEFAULT_LIST, help="Comma-separated list (can include parentheses like 249(애))")
    ap.add_argument("--dry_run", action="store_true", help="Print what would be deleted without deleting")
    args = ap.parse_args()

    out_root = args.output_folder
    key_dir = os.path.join(out_root, "keypoints")
    vis2_dir = os.path.join(out_root, "viz")
    summary_path = os.path.join(out_root, "summary.json")

    ids = parse_ids(args.ids)
    if not ids:
        print("[WARN] No ids parsed. Nothing to do.")
        return

    # Build a set of possible stems to match
    target_stems = set()
    for n in ids:
        target_stems |= stem_candidates(n)

    # --- 1) Delete per-stem artifacts ---
    deleted_any = False
    for stem in sorted(target_stems):
        # meta.json
        meta_path = os.path.join(out_root, f"{stem}_meta.json")
        deleted_any |= rm(meta_path, args.dry_run)

        # keypoints (all persons)
        if os.path.isdir(key_dir):
            deleted_any |= rm_glob(os.path.join(key_dir, f"{stem}_p*_keypoints.csv"), args.dry_run)
            deleted_any |= rm_glob(os.path.join(key_dir, f"{stem}_p*_keypoints.npz"), args.dry_run)

        # vis2
        if os.path.isdir(vis2_dir):
            deleted_any |= rm(os.path.join(vis2_dir, f"{stem}_vis2.jpg"), args.dry_run)
            deleted_any |= rm(os.path.join(vis2_dir, f"{stem}.png"), args.dry_run)
            deleted_any |= rm(os.path.join(vis2_dir, f"{stem}.jpeg"), args.dry_run)
            deleted_any |= rm(os.path.join(vis2_dir, f"{stem}.webp"), args.dry_run)

    # --- 2) Update summary.json (remove entries whose image stem matches) ---
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            try:
                summary = json.load(f)
            except json.JSONDecodeError:
                print(f"[ERROR] summary.json is not valid JSON: {summary_path}")
                summary = None

        if isinstance(summary, list):
            def get_stem_from_item(it):
                # Prefer "image" path -> basename stem
                img = it.get("image", "")
                base = os.path.basename(img)
                stem = os.path.splitext(base)[0]
                return stem

            before = len(summary)
            new_summary = [it for it in summary if get_stem_from_item(it) not in target_stems]
            after = len(new_summary)

            if before != after:
                if args.dry_run:
                    print(f"[DRY] would update summary.json: {before} -> {after}")
                else:
                    with open(summary_path, "w") as f:
                        json.dump(new_summary, f, indent=2)
                    print(f"[OK]  updated summary.json: {before} -> {after}")
            else:
                print(f"[OK]  summary.json unchanged (no matching stems). size={before}")
        else:
            print(f"[WARN] summary.json is not a list. Skipping update: {summary_path}")
    else:
        print(f"[WARN] summary.json not found: {summary_path}")

    if not deleted_any:
        print("[INFO] No files matched (nothing deleted).")
    else:
        print("[DONE] Deletion finished.")


if __name__ == "__main__":
    main()
