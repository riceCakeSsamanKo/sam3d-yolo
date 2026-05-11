#!/usr/bin/env python3
"""Convert an MP4/video file to a GIF.

Example:
    python tools/mp4_to_gif.py input.mp4 -o output.gif --fps 10 --max-width 640
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert an MP4/video file to a GIF.")
    parser.add_argument("input", type=Path, help="Input video path, e.g. input.mp4")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output GIF path. Defaults to input filename with .gif extension.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Output GIF FPS. Default: 10",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=0,
        help="Resize while preserving aspect ratio if frame width is larger. 0 disables.",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Start time in seconds. Default: 0",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Clip duration in seconds. 0 means until the end.",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=0,
        help="GIF loop count. 0 means infinite loop. Default: 0",
    )
    return parser.parse_args()


def resize_frame(frame_rgb, max_width: int):
    if max_width <= 0:
        return frame_rgb

    height, width = frame_rgb.shape[:2]
    if width <= max_width:
        return frame_rgb

    scale = max_width / float(width)
    new_size = (max_width, max(1, int(round(height * scale))))
    return cv2.resize(frame_rgb, new_size, interpolation=cv2.INTER_AREA)


def convert_video_to_gif(
    input_path: Path,
    output_path: Path,
    fps: float,
    max_width: int,
    start: float,
    duration: float,
    loop: int,
) -> None:
    if fps <= 0:
        raise ValueError("--fps must be greater than 0.")
    if start < 0:
        raise ValueError("--start must be greater than or equal to 0.")
    if duration < 0:
        raise ValueError("--duration must be greater than or equal to 0.")
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if source_fps <= 0:
        source_fps = fps

    start_frame = int(round(start * source_fps))
    end_frame = None
    if duration > 0:
        end_frame = start_frame + int(round(duration * source_fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    sample_interval_sec = 1.0 / fps
    next_sample_sec = start
    gif_frames: list[Image.Image] = []

    frame_idx = start_frame
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if end_frame is not None and frame_idx >= end_frame:
            break

        timestamp_sec = frame_idx / source_fps
        if timestamp_sec + (0.5 / source_fps) >= next_sample_sec:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb = resize_frame(frame_rgb, max_width)
            gif_frames.append(Image.fromarray(frame_rgb))
            next_sample_sec += sample_interval_sec

        frame_idx += 1

    cap.release()

    if not gif_frames:
        raise RuntimeError("No frames were extracted from the input video.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / fps))
    first_frame, rest_frames = gif_frames[0], gif_frames[1:]
    first_frame.save(
        output_path,
        save_all=True,
        append_images=rest_frames,
        duration=duration_ms,
        loop=loop,
        optimize=True,
    )

    print(f"Saved GIF: {output_path}")
    print(f"Frames: {len(gif_frames)}, fps: {fps:g}, duration_ms: {duration_ms}")


def main() -> None:
    args = parse_args()
    output_path = args.output or args.input.with_suffix(".gif")
    convert_video_to_gif(
        input_path=args.input,
        output_path=output_path,
        fps=args.fps,
        max_width=args.max_width,
        start=args.start,
        duration=args.duration,
        loop=args.loop,
    )


if __name__ == "__main__":
    main()
