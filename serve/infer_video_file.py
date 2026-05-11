from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

try:
    from serve.fastapi_app import (
        DEFAULT_CHECKPOINT,
        DEFAULT_MHR,
        DEFAULT_YOLO,
        ServerSettings,
        _draw_people_overlay,
        _load_runtime,
        _run_single_image_inference,
    )
except ImportError:
    from fastapi_app import (
        DEFAULT_CHECKPOINT,
        DEFAULT_MHR,
        DEFAULT_YOLO,
        ServerSettings,
        _draw_people_overlay,
        _load_runtime,
        _run_single_image_inference,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO + SAM3D on a local video file.")
    parser.add_argument("--input-video", required=True)
    parser.add_argument("--output-root", default="/tmp/sam3d_video_file_outputs")
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mhr-path", default=DEFAULT_MHR)
    parser.add_argument("--detector-path", default=DEFAULT_YOLO)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bbox-thresh", type=float, default=0.25)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--yolo-half", dest="yolo_half", action="store_true", default=True)
    parser.add_argument("--no-yolo-half", dest="yolo_half", action="store_false")
    parser.add_argument("--max-people", type=int, default=1)
    parser.add_argument("--keypoint-set", choices=["coco17", "mhr70"], default="coco17")
    parser.add_argument("--inference-type", choices=["full", "body", "hand"], default="body")
    parser.add_argument("--fov-name", default="", help="Use empty string to skip FOV estimation for faster overlays.")
    parser.add_argument("--fov-path", default="")
    parser.add_argument("--sample-fps", type=float, default=5.0, help="Process sampled frames at this FPS. <=0 means every frame.")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum sampled frames to process. <=0 means no limit.")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--progress-every", type=int, default=5)
    return parser.parse_args()


def make_settings(args: argparse.Namespace) -> ServerSettings:
    return ServerSettings(
        checkpoint_path=args.checkpoint_path,
        mhr_path=args.mhr_path,
        detector_path=args.detector_path,
        device=args.device,
        fov_name=args.fov_name,
        fov_path=args.fov_path,
        bbox_thresh=args.bbox_thresh,
        inference_type=args.inference_type,
        detector_name="yolo",
        yolo_model_path=args.detector_path,
        yolo_imgsz=args.yolo_imgsz,
        yolo_conf=args.bbox_thresh,
        yolo_iou=args.yolo_iou,
        yolo_half=args.yolo_half,
    )


def new_job_dir(output_root: Path) -> tuple[str, Path]:
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    job_dir = output_root / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    return job_id, job_dir


def main() -> None:
    args = parse_args()
    input_video = Path(args.input_video)
    if not input_video.exists():
        raise FileNotFoundError(input_video)
    args.max_people = max(args.max_people, 1)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    print("Loading YOLO + SAM3D runtime...", flush=True)
    runtime = _load_runtime(make_settings(args))

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    if width <= 0 or height <= 0:
        raise RuntimeError("Could not read video width/height")

    if args.sample_fps and args.sample_fps > 0:
        output_fps = min(float(args.sample_fps), source_fps)
        frame_stride = max(int(round(source_fps / output_fps)), 1)
    else:
        output_fps = source_fps
        frame_stride = 1

    job_id, job_dir = new_job_dir(Path(args.output_root))
    overlay_path = job_dir / "overlay.mp4"
    results_path = job_dir / "results.json"
    summary_path = job_dir / "summary.json"

    writer = None
    if not args.no_overlay:
        writer = cv2.VideoWriter(
            str(overlay_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            writer = None
            print("Warning: failed to open overlay writer; continuing without overlay.", flush=True)

    frame_results: list[dict[str, Any]] = []
    raw_frame_idx = -1
    sampled = 0
    total_det_ms = 0.0
    total_pose_ms = 0.0
    total_start = time.perf_counter()

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            raw_frame_idx += 1
            if raw_frame_idx % frame_stride != 0:
                continue
            if args.max_frames > 0 and sampled >= args.max_frames:
                break

            frame_start = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            people, render_people, det_ms, pose_ms = _run_single_image_inference(
                runtime=runtime,
                image_rgb=frame_rgb,
                image_bgr=frame_bgr,
                bbox_thresh=args.bbox_thresh,
                keypoint_set=args.keypoint_set,
                max_people=args.max_people,
            )
            frame_ms = (time.perf_counter() - frame_start) * 1000.0
            sampled += 1
            total_det_ms += det_ms
            total_pose_ms += pose_ms

            if writer is not None:
                writer.write(_draw_people_overlay(frame_bgr, render_people))

            item = {
                "frame_index": raw_frame_idx,
                "sample_index": sampled - 1,
                "timestamp_ms": round(raw_frame_idx / source_fps * 1000.0, 2),
                "people_count": len(people),
                "people": people,
                "timing_ms": {
                    "detection": round(det_ms, 2),
                    "pose": round(pose_ms, 2),
                    "total": round(frame_ms, 2),
                },
            }
            frame_results.append(item)

            if args.progress_every > 0 and sampled % args.progress_every == 0:
                elapsed = time.perf_counter() - total_start
                print(
                    json.dumps(
                        {
                            "sampled_frames": sampled,
                            "last_raw_frame": raw_frame_idx,
                            "people": len(people),
                            "last_ms": round(frame_ms, 2),
                            "sampled_fps": round(sampled / elapsed, 3),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    total_ms = (time.perf_counter() - total_start) * 1000.0
    results_payload = {
        "job_id": job_id,
        "input_video": str(input_video),
        "model": runtime.settings.model_name,
        "detector": "yolo",
        "detector_path": args.detector_path,
        "device": runtime.device,
        "inference_type": args.inference_type,
        "keypoint_set": args.keypoint_set,
        "source_video": {
            "width": width,
            "height": height,
            "source_fps": round(source_fps, 3),
            "source_frame_count": source_frame_count,
        },
        "sampling": {
            "sample_fps": round(output_fps, 3),
            "frame_stride": frame_stride,
            "max_frames": args.max_frames,
        },
        "frames": frame_results,
    }
    results_path.write_text(json.dumps(results_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_payload = {
        "job_id": job_id,
        "input_video": str(input_video),
        "frames_processed": sampled,
        "people_total": int(sum(item["people_count"] for item in frame_results)),
        "timing_ms": {
            "detection_total": round(total_det_ms, 2),
            "pose_total": round(total_pose_ms, 2),
            "request_total": round(total_ms, 2),
        },
        "throughput": {
            "sampled_frames_per_sec": round(sampled / (total_ms / 1000.0), 4) if total_ms > 0 else 0.0,
            "mean_ms_per_sampled_frame": round(total_ms / sampled, 2) if sampled else 0.0,
        },
        "artifacts": {
            "job_dir": str(job_dir),
            "results_json": str(results_path),
            "summary_json": str(summary_path),
            "overlay_video": str(overlay_path) if writer is not None or overlay_path.exists() else None,
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
