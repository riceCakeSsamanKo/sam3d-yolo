# FastAPI Mobile Inference Skeleton

This folder contains a lightweight FastAPI server skeleton for:

- `ViTDet` person detection
- `sam-3d-body-vith` pose inference
- `body` mode
- multi-image zip response for mobile clients
- video upload -> overlay mp4 response

## Install extra packages

Use the existing `sam_3d_body` environment, then add:

```bash
pip install fastapi uvicorn python-multipart
```

## Run

```bash
bash /home/mulsoap0504/sam-3d-body/serve/run_server.sh
```

Default host/port:

- `0.0.0.0:8000`

## Main endpoints

- `POST /v1/infer/images`
- `POST /v1/infer/video`
- `GET /artifacts/{job_id}/{filename}`

Multipart field:

- `file`: one or more image file uploads. Repeat `file` for multiple images.

Optional query params:

- `bbox_thresh`: override detector score threshold
- `keypoint_set`: `coco17` or `mhr70`
- `max_people`: limit detections per request

## Example curl

```bash
curl -X POST "http://127.0.0.1:8000/v1/infer/images?keypoint_set=coco17&max_people=5&yolo_model=m" \
  -F "file=@/home/mulsoap0504/OC_Human/images_test_split/000192.jpg" \
  -F "file=@/home/mulsoap0504/OC_Human/images_test_split/000193.jpg" \
  --output result.zip
```

The zip contains files directly at the archive root: `overlay_000.png`, `overlay_001.png`, `results.json`, and `summary.json`.

## Example curl for video

```bash
curl -X POST "http://127.0.0.1:8000/v1/infer/video?keypoint_set=coco17&max_people=1&max_frames=0&render_overlay=true&yolo_model=m" \
  -F "file=@/path/to/input.mp4" \
  --output overlay.mp4
```

The response body is the processed video file itself.

## Response shape

The image endpoint zip metadata returns:

- model / detector metadata
- one entry per uploaded image
- one entry per detected person
- `bbox_xyxy`
- `detection_score`
- `keypoints_2d`
- `artifacts.overlay_image` as the overlay PNG filename inside the returned zip
- `inference_time_ms` and `inference_time_sec` top-level fields
- simple timing breakdown in milliseconds

This skeleton is intentionally conservative:

- one shared model instance
- single-process GPU inference
- lock-based request serialization for safer GPU access
- video inference is synchronous and frame-by-frame

## YOLO detector

The server can use the local Ultralytics YOLO checkpoints instead of ViTDet:

```bash
SAM3D_DETECTOR_NAME=yolo \
SAM3D_YOLO_MODEL_PATH=/home/mulsoap0504/sam-3d-body/checkpoints/yolo/yolo26s.pt \
bash /home/mulsoap0504/sam-3d-body/serve/run_server.sh
```

YOLO-specific knobs:

- Request query `yolo_model=s|m|l|x` chooses YOLO26-s/m/l/x per image or video request. Default is `m`.
- `SAM3D_YOLO_IMGSZ` default `640`
- `SAM3D_YOLO_CONF` default `0.25`
- `SAM3D_YOLO_IOU` default `0.7`
- `SAM3D_YOLO_HALF` default `1`

Per-request `bbox_thresh` still overrides the detector threshold.

## Realtime webcam demo

This follows the ProbPose-style realtime pattern: the webcam/display loop keeps running, while YOLO + SAM3D inference runs in a background worker on the newest available frame. Old frames are dropped instead of queued.

```bash
cd /home/mulsoap0504/sam-3d-body
/data/miniconda3/envs/sam_3d_body/bin/python serve/realtime_webcam_demo.py \
  --detector-path /home/mulsoap0504/sam-3d-body/checkpoints/yolo/yolo26s.pt \
  --camera 0 \
  --width 640 \
  --height 480 \
  --max-people 1 \
  --bbox-thresh 0.25
```

For a ProbPose-like 10fps display, use the 10fps mode. SAM3D still runs asynchronously; keypoints are tracked between SAM3D updates with optical flow:

```bash
cd /home/mulsoap0504/sam-3d-body
/data/miniconda3/envs/sam_3d_body/bin/python serve/realtime_webcam_demo.py \
  --detector-path /home/mulsoap0504/sam-3d-body/checkpoints/yolo/yolo26s.pt \
  --camera 0 \
  --width 640 \
  --height 480 \
  --max-people 1 \
  --bbox-thresh 0.25 \
  --ten-fps-mode
```

Useful speed/latency tradeoffs:

- `--ten-fps-mode` sets `--target-display-fps 10`, enables optical-flow tracking, uses `--yolo-imgsz 512`, and disables FOV estimation unless overridden.
- `--max-people 1` keeps SAM3D work bounded for webcam use.
- `--infer-every-n-frames 2` or `3` lowers GPU pressure while display FPS stays high.
- `--yolo-imgsz 512` can reduce detector time.
- `--fov-name ""` disables FOV estimation if you only need the overlay/keypoints path.
- `--no-track-between-sam3d` falls back to holding the last SAM3D result without optical-flow tracking.

## Local video file inference

For a local video path, use the file CLI. It writes `overlay.mp4`, `results.json`, and `summary.json` under the output root:

```bash
cd /home/mulsoap0504/sam-3d-body
/data/miniconda3/envs/sam_3d_body/bin/python serve/infer_video_file.py \
  --input-video "/path/to/input.mov" \
  --output-root /home/mulsoap0504/sam-3d-body/serve/outputs_video_file \
  --detector-path /home/mulsoap0504/sam-3d-body/checkpoints/yolo/yolo26s.pt \
  --sample-fps 0 \
  --max-people 1 \
  --bbox-thresh 0.25 \
  --fov-name ""
```

Use `--sample-fps 5` for faster sampled output, or `--sample-fps 0` to process every frame.
