from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import torch

try:
    from serve.fastapi_app import (
        DEFAULT_CHECKPOINT,
        DEFAULT_MHR,
        ServerSettings,
        _draw_people_overlay,
        _load_runtime,
        _run_single_image_inference,
    )
except ImportError:
    from fastapi_app import (
        DEFAULT_CHECKPOINT,
        DEFAULT_MHR,
        ServerSettings,
        _draw_people_overlay,
        _load_runtime,
        _run_single_image_inference,
    )

DEFAULT_YOLO26M = "/home/mulsoap0504/sam-3d-body/checkpoints/yolo/yolo26m.pt"
VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO + SAM3D on every video in a directory.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-root", default="/tmp/sam3d_video_dir_outputs")
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mhr-path", default=DEFAULT_MHR)
    parser.add_argument("--detector-path", default=DEFAULT_YOLO26M)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bbox-thresh", type=float, default=0.25)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--yolo-half", dest="yolo_half", action="store_true", default=True)
    parser.add_argument("--no-yolo-half", dest="yolo_half", action="store_false")
    parser.add_argument("--max-people", type=int, default=1)
    parser.add_argument("--keypoint-set", choices=["coco17", "mhr70"], default="coco17")
    parser.add_argument("--inference-type", choices=["full", "body", "hand"], default="body")
    parser.add_argument("--fov-name", default="")
    parser.add_argument("--fov-path", default="")
    parser.add_argument("--sample-fps", type=float, default=0.0, help="<=0 means every frame.")
    parser.add_argument("--max-frames-per-video", type=int, default=0, help="<=0 means no limit.")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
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


def list_videos(input_dir: Path) -> list[Path]:
    return sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def safe_video_dir_name(path: Path, index: int) -> str:
    return f"{index:03d}_{path.stem}"


def new_run_dir(output_root: Path) -> tuple[str, Path]:
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def process_video(
    *,
    runtime: Any,
    video_path: Path,
    video_dir: Path,
    video_index: int,
    video_count: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Could not read video width/height: {video_path}")

    if args.sample_fps and args.sample_fps > 0:
        output_fps = min(float(args.sample_fps), source_fps)
        frame_stride = max(int(round(source_fps / output_fps)), 1)
    else:
        output_fps = source_fps
        frame_stride = 1

    video_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = video_dir / "overlay.mp4"
    results_path = video_dir / "results.json"
    summary_path = video_dir / "summary.json"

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
            print(f"Warning: failed to open overlay writer for {video_path.name}", flush=True)

    frame_results: list[dict[str, Any]] = []
    raw_frame_idx = -1
    sampled = 0
    total_det_ms = 0.0
    total_pose_ms = 0.0
    total_start = time.perf_counter()

    print(
        json.dumps(
            {
                "event": "video_start",
                "video_index": video_index,
                "video_count": video_count,
                "file": video_path.name,
                "width": width,
                "height": height,
                "source_fps": round(source_fps, 3),
                "source_frame_count": source_frame_count,
                "frame_stride": frame_stride,
                "output_fps": round(output_fps, 3),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            raw_frame_idx += 1
            if raw_frame_idx % frame_stride != 0:
                continue
            if args.max_frames_per_video > 0 and sampled >= args.max_frames_per_video:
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

            frame_results.append(
                {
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
            )

            if args.progress_every > 0 and sampled % args.progress_every == 0:
                elapsed = time.perf_counter() - total_start
                print(
                    json.dumps(
                        {
                            "event": "video_progress",
                            "video_index": video_index,
                            "file": video_path.name,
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
        "input_video": str(video_path),
        "detector": "yolo",
        "detector_path": args.detector_path,
        "model": runtime.settings.model_name,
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
            "max_frames_per_video": args.max_frames_per_video,
        },
        "frames": frame_results,
    }
    results_path.write_text(json.dumps(results_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_payload = {
        "input_video": str(video_path),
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
            "video_dir": str(video_dir),
            "results_json": str(results_path),
            "summary_json": str(summary_path),
            "overlay_video": str(overlay_path) if overlay_path.exists() else None,
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "video_done",
                "video_index": video_index,
                "video_count": video_count,
                "file": video_path.name,
                "frames_processed": sampled,
                "people_total": summary_payload["people_total"],
                "mean_ms_per_sampled_frame": summary_payload["throughput"]["mean_ms_per_sampled_frame"],
                "video_dir": str(video_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return summary_payload


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    args.max_people = max(args.max_people, 1)

    videos = list_videos(input_dir)
    if not videos:
        raise FileNotFoundError(f"No videos found in {input_dir}")

    output_root = Path(args.output_root)
    run_id, run_dir = new_run_dir(output_root)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    print(
        json.dumps(
            {
                "event": "run_start",
                "run_id": run_id,
                "input_dir": str(input_dir),
                "output_dir": str(run_dir),
                "video_count": len(videos),
                "detector_path": args.detector_path,
                "checkpoint_path": args.checkpoint_path,
                "sample_fps": args.sample_fps,
                "max_people": args.max_people,
                "fov_name": args.fov_name,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    runtime = _load_runtime(make_settings(args))
    run_start = time.perf_counter()
    summaries = []
    failures = []

    for index, video_path in enumerate(videos, start=1):
        video_dir = run_dir / safe_video_dir_name(video_path, index)
        if args.skip_existing and (video_dir / "summary.json").exists():
            with (video_dir / "summary.json").open(encoding="utf-8") as f:
                summaries.append(json.load(f))
            continue
        try:
            summaries.append(
                process_video(
                    runtime=runtime,
                    video_path=video_path,
                    video_dir=video_dir,
                    video_index=index,
                    video_count=len(videos),
                    args=args,
                )
            )
        except Exception as exc:
            failure = {"input_video": str(video_path), "error": repr(exc)}
            failures.append(failure)
            print(json.dumps({"event": "video_failed", **failure}, ensure_ascii=False), flush=True)

    run_total_ms = (time.perf_counter() - run_start) * 1000.0
    aggregate = {
        "run_id": run_id,
        "input_dir": str(input_dir),
        "output_dir": str(run_dir),
        "detector": "yolo",
        "detector_path": args.detector_path,
        "model": runtime.settings.model_name,
        "checkpoint_path": args.checkpoint_path,
        "inference_type": args.inference_type,
        "keypoint_set": args.keypoint_set,
        "sample_fps": args.sample_fps,
        "max_people": args.max_people,
        "videos_total": len(videos),
        "videos_succeeded": len(summaries),
        "videos_failed": len(failures),
        "frames_processed_total": int(sum(item["frames_processed"] for item in summaries)),
        "people_total": int(sum(item["people_total"] for item in summaries)),
        "timing_ms": {
            "detection_total": round(sum(item["timing_ms"]["detection_total"] for item in summaries), 2),
            "pose_total": round(sum(item["timing_ms"]["pose_total"] for item in summaries), 2),
            "run_total": round(run_total_ms, 2),
        },
        "throughput": {
            "frames_per_sec": round(sum(item["frames_processed"] for item in summaries) / (run_total_ms / 1000.0), 4) if run_total_ms > 0 else 0.0,
            "mean_ms_per_frame": round(run_total_ms / sum(item["frames_processed"] for item in summaries), 2) if summaries and sum(item["frames_processed"] for item in summaries) else 0.0,
        },
        "videos": summaries,
        "failures": failures,
    }
    aggregate_path = run_dir / "aggregate_summary.json"
    aggregate_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"event": "run_done", "aggregate_summary": str(aggregate_path), **aggregate}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
