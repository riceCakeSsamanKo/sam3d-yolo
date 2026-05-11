from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2


DEFAULT_DATASET_ROOT = Path(
    "/home/mulsoap0504/성모 평가 데이터셋/images/아나파 연구원 어깨 사진 데이터"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/home/mulsoap0504/성모 평가 데이터셋/annotations/sam3d_coco17_preannotations"
)
DEFAULT_OVERLAY_ROOT = Path(
    "/home/mulsoap0504/성모 평가 데이터셋/annotations/sam3d_coco17_preannotation_overlays"
)
DEFAULT_CHECKPOINT = (
    "/home/mulsoap0504/sam-3d-body/checkpoints/sam-3d-body-vith/model.ckpt"
)
DEFAULT_MHR = (
    "/home/mulsoap0504/sam-3d-body/checkpoints/sam-3d-body-vith/assets/mhr_model.pt"
)
DEFAULT_YOLO = "/home/mulsoap0504/sam-3d-body/checkpoints/yolo/yolo26m.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_original_images(input_root: Path) -> list[Path]:
    images: list[Path] = []
    for original_dir in sorted(input_root.glob("**/원본")):
        if not original_dir.is_dir():
            continue
        for image_path in sorted(original_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                images.append(image_path)
    return images


def load_sam3d_helpers() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from serve.fastapi_app import (
        ServerSettings,
        _decode_image,
        _draw_people_overlay,
        _load_runtime,
        _run_single_image_inference,
    )

    return {
        "ServerSettings": ServerSettings,
        "_decode_image": _decode_image,
        "_draw_people_overlay": _draw_people_overlay,
        "_load_runtime": _load_runtime,
        "_run_single_image_inference": _run_single_image_inference,
    }


def make_settings(args: argparse.Namespace, server_settings_cls: Any) -> Any:
    return server_settings_cls(
        checkpoint_path=args.checkpoint_path,
        mhr_path=args.mhr_path,
        detector_path=args.detector_path,
        device=args.device,
        fov_name=args.fov_name,
        fov_path=args.fov_path,
        bbox_thresh=args.bbox_thresh,
        inference_type=args.inference_type,
        detector_name=args.detector_name,
        yolo_model_path=args.detector_path or DEFAULT_YOLO,
        yolo_imgsz=args.yolo_imgsz,
        yolo_conf=args.bbox_thresh,
        yolo_iou=args.yolo_iou,
        yolo_half=args.yolo_half,
    )


def output_json_path(input_root: Path, output_root: Path, image_path: Path) -> Path:
    relative_path = image_path.relative_to(input_root)
    return (output_root / relative_path).with_suffix(".json")


def output_overlay_path(input_root: Path, overlay_root: Path, image_path: Path) -> Path:
    relative_path = image_path.relative_to(input_root)
    return (overlay_root / relative_path).with_suffix(".jpg")


def infer_image_via_api(
    *,
    api_url: str,
    image_path: Path,
    bbox_thresh: float,
    max_people: int,
    keypoint_set: str,
    yolo_model: str,
) -> dict[str, Any]:
    boundary = f"----sam3d-coco17-{int(time.time() * 1000)}"
    image_bytes = image_path.read_bytes()
    query = urllib.parse.urlencode(
        {
            "bbox_thresh": bbox_thresh,
            "max_people": max_people,
            "keypoint_set": keypoint_set,
            "yolo_model": yolo_model,
        }
    )
    url = api_url
    if "?" in url:
        url = f"{url}&{query}"
    else:
        url = f"{url}?{query}"

    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            (
                'Content-Disposition: form-data; name="file"; '
                f'filename="{image_path.name}"\r\n'
            ).encode(),
            b"Content-Type: application/octet-stream\r\n\r\n",
            image_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API request failed with HTTP {exc.code}: {detail}") from exc


def build_payload(
    *,
    image_path: Path,
    input_root: Path,
    runtime: Any | None,
    keypoint_set: str,
    people: list[dict[str, Any]],
    det_ms: float,
    pose_ms: float,
    total_ms: float,
) -> dict[str, Any]:
    inference_ms = det_ms + pose_ms
    return {
        "filename": image_path.name,
        "image_path": str(image_path),
        "relative_image_path": str(image_path.relative_to(input_root)),
        "width": None,
        "height": None,
        "keypoint_set": keypoint_set,
        "people_count": len(people),
        "people": [
            {
                "person_id": person["person_id"],
                "keypoints_2d": person["keypoints_2d"],
                "bbox_xyxy": person.get("bbox_xyxy"),
                "detection_score": person.get("detection_score"),
                "visibility": [
                    2 if point[0] > 0 and point[1] > 0 else 0
                    for point in person["keypoints_2d"]
                ],
            }
            for person in people
        ],
        "annotation": {
            "source": "sam3d_preannotate_coco17_dataset",
            "model": runtime.settings.model_name if runtime is not None else None,
            "detector": runtime.settings.detector_name if runtime is not None else None,
            "device": runtime.device if runtime is not None else None,
            "inference_type": runtime.settings.inference_type if runtime is not None else None,
        },
        "timing_ms": {
            "detection": round(det_ms, 2),
            "pose": round(pose_ms, 2),
            "inference_total": round(inference_ms, 2),
            "request_total": round(total_ms, 2),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-annotate every */원본 image with SAM3D COCO17 keypoints."
    )
    parser.add_argument("--input-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mhr-path", default=DEFAULT_MHR)
    parser.add_argument("--detector-name", choices=["yolo", "vitdet"], default="yolo")
    parser.add_argument("--detector-path", default=DEFAULT_YOLO)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bbox-thresh", type=float, default=0.25)
    parser.add_argument("--max-people", type=int, default=2)
    parser.add_argument("--keypoint-set", choices=["coco17"], default="coco17")
    parser.add_argument("--inference-type", choices=["full", "body", "hand"], default="body")
    parser.add_argument("--fov-name", default="", help="Empty string skips FOV estimation for speed.")
    parser.add_argument("--fov-path", default="")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--yolo-half", dest="yolo_half", action="store_true", default=True)
    parser.add_argument("--no-yolo-half", dest="yolo_half", action="store_false")
    parser.add_argument("--resume", action="store_true", help="Skip images whose JSON already exists.")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N images. 0 means all.")
    parser.add_argument("--write-overlays", action="store_true")
    parser.add_argument("--overlay-root", default=str(DEFAULT_OVERLAY_ROOT))
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--api-url",
        default="",
        help="Use a running FastAPI /v1/infer/image endpoint instead of loading SAM3D locally.",
    )
    parser.add_argument("--api-yolo-model", default="m")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    overlay_root = Path(args.overlay_root)
    if args.api_url and args.write_overlays:
        raise RuntimeError("--write-overlays is only available without --api-url")

    images = find_original_images(input_root)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No images found under */원본 folders: {input_root}")

    helpers: dict[str, Any] | None = None
    runtime = None
    if args.api_url:
        print(f"Using API for {len(images)} images: {args.api_url}", flush=True)
    else:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        print(f"Loading runtime for {len(images)} images...", flush=True)
        helpers = load_sam3d_helpers()
        runtime = helpers["_load_runtime"](make_settings(args, helpers["ServerSettings"]))

    completed = 0
    skipped = 0
    failures: list[dict[str, str]] = []
    total_start = time.perf_counter()

    for index, image_path in enumerate(images, start=1):
        json_path = output_json_path(input_root, output_root, image_path)
        if args.resume and json_path.exists():
            skipped += 1
            continue

        try:
            item_start = time.perf_counter()
            if args.api_url:
                api_payload = infer_image_via_api(
                    api_url=args.api_url,
                    image_path=image_path,
                    bbox_thresh=args.bbox_thresh,
                    max_people=args.max_people,
                    keypoint_set=args.keypoint_set,
                    yolo_model=args.api_yolo_model,
                )
                people = [
                    {
                        "person_id": person["person_id"],
                        "keypoints_2d": person["keypoints_2d"],
                    }
                    for person in api_payload.get("people", [])
                ]
                render_people = []
                det_ms = float(api_payload.get("timing_ms", {}).get("detection", 0.0))
                pose_ms = float(api_payload.get("timing_ms", {}).get("pose", 0.0))
                total_ms = (time.perf_counter() - item_start) * 1000.0
                width = int(api_payload.get("width", 0))
                height = int(api_payload.get("height", 0))
            else:
                assert helpers is not None
                image_bytes = image_path.read_bytes()
                image_rgb = helpers["_decode_image"](image_bytes)
                image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                people, render_people, det_ms, pose_ms = helpers["_run_single_image_inference"](
                    runtime=runtime,
                    image_rgb=image_rgb,
                    image_bgr=image_bgr,
                    bbox_thresh=args.bbox_thresh,
                    keypoint_set=args.keypoint_set,
                    max_people=args.max_people,
                )
                total_ms = (time.perf_counter() - item_start) * 1000.0
                width = int(image_rgb.shape[1])
                height = int(image_rgb.shape[0])

            payload = build_payload(
                image_path=image_path,
                input_root=input_root,
                runtime=runtime,
                keypoint_set=args.keypoint_set,
                people=people,
                det_ms=det_ms,
                pose_ms=pose_ms,
                total_ms=total_ms,
            )
            payload["width"] = width
            payload["height"] = height
            if args.api_url:
                payload["annotation"]["source"] = "sam3d_fastapi_preannotate_coco17_dataset"
                payload["annotation"]["api_url"] = args.api_url

            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

            if args.write_overlays:
                assert helpers is not None
                overlay_path = output_overlay_path(input_root, overlay_root, image_path)
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                overlay_bgr = helpers["_draw_people_overlay"](image_bgr, render_people)
                if not cv2.imwrite(str(overlay_path), overlay_bgr):
                    raise RuntimeError(f"Failed to write overlay: {overlay_path}")

            completed += 1
            if args.progress_every > 0 and index % args.progress_every == 0:
                elapsed = time.perf_counter() - total_start
                print(
                    json.dumps(
                        {
                            "seen": index,
                            "completed": completed,
                            "skipped": skipped,
                            "failed": len(failures),
                            "elapsed_sec": round(elapsed, 2),
                            "last_json": str(json_path),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        except Exception as exc:
            failures.append({"image": str(image_path), "error": str(exc)})
            print(f"FAILED {image_path}: {exc}", flush=True)

    manifest = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "image_count": len(images),
        "completed": completed,
        "skipped": skipped,
        "failed": len(failures),
        "failures": failures,
        "elapsed_sec": round(time.perf_counter() - total_start, 2),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
