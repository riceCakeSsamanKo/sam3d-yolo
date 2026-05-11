from __future__ import annotations

import argparse
import queue
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch

try:
    from serve.fastapi_app import (
        DEFAULT_CHECKPOINT,
        DEFAULT_MHR,
        DEFAULT_YOLO,
        RuntimeState,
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
        RuntimeState,
        ServerSettings,
        _draw_people_overlay,
        _load_runtime,
        _run_single_image_inference,
    )


@dataclass
class SharedResult:
    frame_index: int = -1
    people_count: int = 0
    render_people: list[dict[str, Any]] = field(default_factory=list)
    frame_gray: np.ndarray | None = None
    det_ms: float = 0.0
    pose_ms: float = 0.0
    total_ms: float = 0.0
    infer_fps: float = 0.0
    updated_at: float = 0.0
    error: str = ""


@dataclass
class FlowTracker:
    prev_gray: np.ndarray | None = None
    render_people: list[dict[str, Any]] = field(default_factory=list)
    last_result_frame_index: int = -1
    tracked_frame_index: int = -1
    valid_ratio: float = 0.0

    def reset(
        self,
        *,
        frame_index: int,
        frame_gray: np.ndarray,
        render_people: list[dict[str, Any]],
    ) -> None:
        self.prev_gray = frame_gray.copy()
        self.render_people = _clone_render_people(render_people)
        self.last_result_frame_index = frame_index
        self.tracked_frame_index = frame_index
        self.valid_ratio = 1.0 if self.render_people else 0.0

    def track_to(self, *, frame_index: int, frame_gray: np.ndarray) -> list[dict[str, Any]]:
        if self.prev_gray is None or frame_index <= self.tracked_frame_index:
            return _clone_render_people(self.render_people)
        if not self.render_people:
            self.prev_gray = frame_gray.copy()
            self.tracked_frame_index = frame_index
            self.valid_ratio = 0.0
            return []

        points, slices = _collect_keypoints(self.render_people)
        if len(points) < 3:
            self.prev_gray = frame_gray.copy()
            self.tracked_frame_index = frame_index
            self.valid_ratio = 0.0
            return _clone_render_people(self.render_people)

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            frame_gray,
            points.reshape(-1, 1, 2),
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if next_points is None or status is None:
            self.prev_gray = frame_gray.copy()
            self.tracked_frame_index = frame_index
            self.valid_ratio = 0.0
            return _clone_render_people(self.render_people)

        next_points = next_points.reshape(-1, 2)
        valid = status.reshape(-1).astype(bool)
        self.valid_ratio = float(valid.mean()) if len(valid) else 0.0
        updated_people = _clone_render_people(self.render_people)

        for person_idx, start, end, keypoint_indices in slices:
            if start >= end:
                continue
            person_valid = valid[start:end]
            if not np.any(person_valid):
                continue

            old_points = points[start:end][person_valid]
            new_points = next_points[start:end][person_valid]
            keypoints = np.asarray(updated_people[person_idx]["keypoints_2d"], dtype=np.float32)
            for local_idx, is_valid in enumerate(person_valid):
                if is_valid:
                    keypoints[keypoint_indices[local_idx]] = next_points[start + local_idx]
            updated_people[person_idx]["keypoints_2d"] = keypoints

            delta = np.median(new_points - old_points, axis=0)
            bbox = np.asarray(updated_people[person_idx]["bbox_xyxy"], dtype=np.float32).copy()
            bbox[[0, 2]] += float(delta[0])
            bbox[[1, 3]] += float(delta[1])
            updated_people[person_idx]["bbox_xyxy"] = bbox

        self.prev_gray = frame_gray.copy()
        self.render_people = updated_people
        self.tracked_frame_index = frame_index
        return _clone_render_people(self.render_people)


def _clone_render_people(render_people: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cloned = []
    for person in render_people:
        cloned.append(
            {
                "person_id": person.get("person_id", len(cloned) + 1),
                "bbox_xyxy": np.asarray(person["bbox_xyxy"], dtype=np.float32).copy(),
                "keypoints_2d": np.asarray(person["keypoints_2d"], dtype=np.float32).copy(),
            }
        )
    return cloned


def _collect_keypoints(
    render_people: list[dict[str, Any]],
) -> tuple[np.ndarray, list[tuple[int, int, int, list[int]]]]:
    points = []
    slices = []
    start = 0
    for person_idx, person in enumerate(render_people):
        keypoints = np.asarray(person["keypoints_2d"], dtype=np.float32)
        keypoint_indices = []
        for keypoint_idx, (x, y) in enumerate(keypoints):
            if x > 0 and y > 0 and np.isfinite(x) and np.isfinite(y):
                points.append([float(x), float(y)])
                keypoint_indices.append(keypoint_idx)
        end = len(points)
        slices.append((person_idx, start, end, keypoint_indices))
        start = end
    if not points:
        return np.zeros((0, 2), dtype=np.float32), slices
    return np.asarray(points, dtype=np.float32), slices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Realtime-style webcam demo for YOLO + SAM 3D Body. The display loop "
            "never waits for SAM3D; inference runs on the newest available frame."
        )
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera id.")
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mhr-path", default=DEFAULT_MHR)
    parser.add_argument("--detector-path", default=DEFAULT_YOLO)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--bbox-thresh", type=float, default=0.25)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-iou", type=float, default=0.7)
    parser.add_argument("--yolo-half", dest="yolo_half", action="store_true", default=True)
    parser.add_argument("--no-yolo-half", dest="yolo_half", action="store_false")
    parser.add_argument("--max-people", type=int, default=1)
    parser.add_argument("--keypoint-set", choices=["coco17", "mhr70"], default="coco17")
    parser.add_argument("--inference-type", choices=["full", "body", "hand"], default="body")
    parser.add_argument("--fov-name", default="moge2")
    parser.add_argument("--fov-path", default="")
    parser.add_argument("--infer-every-n-frames", type=int, default=1)
    parser.add_argument("--target-display-fps", type=float, default=0.0)
    parser.add_argument("--ten-fps-mode", action="store_true")
    parser.add_argument("--track-between-sam3d", dest="track_between_sam3d", action="store_true", default=True)
    parser.add_argument("--no-track-between-sam3d", dest="track_between_sam3d", action="store_false")
    parser.add_argument("--flow-history", type=int, default=120)
    parser.add_argument("--flip", action="store_true", help="Horizontally flip webcam frames.")
    parser.add_argument("--headless", action="store_true", help="Do not open a cv2 window.")
    parser.add_argument("--window-name", default="YOLO + SAM3D realtime webcam")
    parser.add_argument("--print-every", type=float, default=2.0)
    return parser.parse_args()


def apply_mode_defaults(args: argparse.Namespace) -> None:
    if not args.ten_fps_mode:
        return
    if args.target_display_fps <= 0:
        args.target_display_fps = 10.0
    if args.yolo_imgsz == 640:
        args.yolo_imgsz = 512
    if args.fov_name == "moge2":
        args.fov_name = ""
    args.track_between_sam3d = True
    args.max_people = max(1, args.max_people)


def put_latest(frame_queue: queue.Queue, item: tuple[int, np.ndarray]) -> None:
    while True:
        try:
            frame_queue.put_nowait(item)
            return
        except queue.Full:
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass


def draw_status(
    frame_bgr: np.ndarray,
    *,
    display_fps: float,
    infer_fps: float,
    det_ms: float,
    pose_ms: float,
    people_count: int,
    result_age_frames: int,
    queue_size: int,
    flow_valid_ratio: float,
    target_display_fps: float,
    tracking_enabled: bool,
) -> np.ndarray:
    mode = "flow" if tracking_enabled else "hold"
    target = f"target {target_display_fps:4.1f}" if target_display_fps > 0 else "target free"
    lines = [
        f"display {display_fps:4.1f} fps | {target} | sam3d {infer_fps:4.2f} fps",
        f"det {det_ms:5.1f} ms | sam3d {pose_ms:6.1f} ms | people {people_count}",
        f"mode {mode} | flow {flow_valid_ratio:4.2f} | age {max(result_age_frames, 0)} frames | q/esc quit",
    ]
    x, y = 10, 24
    line_h = 22
    width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for line in lines)
    cv2.rectangle(frame_bgr, (6, 6), (width + 18, 16 + line_h * len(lines)), (0, 0, 0), -1)
    for idx, line in enumerate(lines):
        cv2.putText(
            frame_bgr,
            line,
            (x, y + idx * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame_bgr


def inference_worker(
    runtime: RuntimeState,
    frame_queue: queue.Queue,
    result: SharedResult,
    result_lock: threading.Lock,
    stop_event: threading.Event,
    args: argparse.Namespace,
) -> None:
    infer_fps_ema = 0.0
    while not stop_event.is_set():
        try:
            frame_index, frame_bgr = frame_queue.get(timeout=0.05)
        except queue.Empty:
            continue

        start = time.perf_counter()
        try:
            frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            people, render_people, det_ms, pose_ms = _run_single_image_inference(
                runtime=runtime,
                image_rgb=frame_rgb,
                image_bgr=frame_bgr,
                bbox_thresh=args.bbox_thresh,
                keypoint_set=args.keypoint_set,
                max_people=args.max_people,
            )
            total_ms = (time.perf_counter() - start) * 1000.0
            instant_fps = 1000.0 / total_ms if total_ms > 0 else 0.0
            infer_fps_ema = instant_fps if infer_fps_ema <= 0 else 0.9 * infer_fps_ema + 0.1 * instant_fps
            with result_lock:
                result.frame_index = frame_index
                result.people_count = len(people)
                result.render_people = _clone_render_people(render_people)
                result.frame_gray = frame_gray
                result.det_ms = det_ms
                result.pose_ms = pose_ms
                result.total_ms = total_ms
                result.infer_fps = infer_fps_ema
                result.updated_at = time.perf_counter()
                result.error = ""
        except Exception as exc:  # Keep the main display loop alive long enough to show the error.
            with result_lock:
                result.error = repr(exc)
            stop_event.set()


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


def replay_tracker_to_current(
    tracker: FlowTracker,
    *,
    frame_history: deque[tuple[int, np.ndarray]],
    current_frame_index: int,
    current_gray: np.ndarray,
) -> list[dict[str, Any]]:
    if tracker.prev_gray is None:
        return []
    for hist_idx, hist_gray in frame_history:
        if tracker.tracked_frame_index < hist_idx <= current_frame_index:
            tracker.track_to(frame_index=hist_idx, frame_gray=hist_gray)
    if tracker.tracked_frame_index < current_frame_index:
        tracker.track_to(frame_index=current_frame_index, frame_gray=current_gray)
    return _clone_render_people(tracker.render_people)


def main() -> None:
    args = parse_args()
    apply_mode_defaults(args)
    args.infer_every_n_frames = max(args.infer_every_n_frames, 1)
    args.max_people = max(args.max_people, 1)
    args.flow_history = max(args.flow_history, 2)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    print("Loading YOLO + SAM3D runtime...", flush=True)
    runtime = _load_runtime(make_settings(args))
    print(
        f"Loaded detector=yolo model={args.detector_path} device={runtime.device} "
        f"imgsz={args.yolo_imgsz} conf={args.bbox_thresh} max_people={args.max_people} "
        f"target_display_fps={args.target_display_fps} track_between_sam3d={args.track_between_sam3d}",
        flush=True,
    )

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera id {args.camera}")
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    frame_queue: queue.Queue = queue.Queue(maxsize=1)
    result = SharedResult()
    result_lock = threading.Lock()
    stop_event = threading.Event()
    tracker = FlowTracker()
    frame_history: deque[tuple[int, np.ndarray]] = deque(maxlen=args.flow_history)
    last_seen_result_frame_index = -1

    def request_stop(*_: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    worker = threading.Thread(
        target=inference_worker,
        args=(runtime, frame_queue, result, result_lock, stop_event, args),
        daemon=True,
    )
    worker.start()

    frame_index = -1
    display_frames = 0
    display_fps = 0.0
    display_t0 = time.perf_counter()
    last_print = display_t0

    try:
        while not stop_event.is_set():
            loop_start = time.perf_counter()
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_index += 1
            if args.flip:
                frame_bgr = cv2.flip(frame_bgr, 1)
            frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            frame_history.append((frame_index, frame_gray.copy()))

            if frame_index % args.infer_every_n_frames == 0:
                put_latest(frame_queue, (frame_index, frame_bgr.copy()))

            with result_lock:
                latest_render_people = _clone_render_people(result.render_people)
                latest_frame_gray = None if result.frame_gray is None else result.frame_gray.copy()
                people_count = result.people_count
                det_ms = result.det_ms
                pose_ms = result.pose_ms
                infer_fps = result.infer_fps
                result_frame_index = result.frame_index
                error = result.error

            render_people = latest_render_people
            if args.track_between_sam3d:
                if (
                    result_frame_index >= 0
                    and result_frame_index != last_seen_result_frame_index
                    and latest_frame_gray is not None
                ):
                    tracker.reset(
                        frame_index=result_frame_index,
                        frame_gray=latest_frame_gray,
                        render_people=latest_render_people,
                    )
                    last_seen_result_frame_index = result_frame_index
                render_people = replay_tracker_to_current(
                    tracker,
                    frame_history=frame_history,
                    current_frame_index=frame_index,
                    current_gray=frame_gray,
                )

            vis = _draw_people_overlay(frame_bgr, render_people)
            now = time.perf_counter()

            result_age = frame_index - result_frame_index if result_frame_index >= 0 else -1
            vis = draw_status(
                vis,
                display_fps=display_fps,
                infer_fps=infer_fps,
                det_ms=det_ms,
                pose_ms=pose_ms,
                people_count=people_count,
                result_age_frames=result_age,
                queue_size=frame_queue.qsize(),
                flow_valid_ratio=tracker.valid_ratio if args.track_between_sam3d else 0.0,
                target_display_fps=args.target_display_fps,
                tracking_enabled=args.track_between_sam3d,
            )

            if error:
                cv2.putText(
                    vis,
                    error[:120],
                    (10, max(40, vis.shape[0] - 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                print(f"Inference worker failed: {error}", flush=True)
                break

            if not args.headless:
                cv2.imshow(args.window_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

            if args.target_display_fps > 0:
                target_dt = 1.0 / args.target_display_fps
                elapsed = time.perf_counter() - loop_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

            display_frames += 1
            now = time.perf_counter()
            if now - display_t0 >= 1.0:
                display_fps = display_frames / (now - display_t0)
                display_frames = 0
                display_t0 = now

            if args.print_every > 0 and now - last_print >= args.print_every:
                print(
                    f"display_fps={display_fps:.1f} target_display_fps={args.target_display_fps:.1f} "
                    f"sam3d_fps={infer_fps:.2f} det_ms={det_ms:.1f} pose_ms={pose_ms:.1f} "
                    f"people={people_count} result_age_frames={result_age} "
                    f"flow_valid={tracker.valid_ratio:.2f}",
                    flush=True,
                )
                last_print = now
    finally:
        stop_event.set()
        worker.join(timeout=2.0)
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
