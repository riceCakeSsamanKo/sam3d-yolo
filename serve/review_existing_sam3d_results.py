from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from serve.manual_coco17_annotator import (
        COCO17_KEYPOINT_NAMES,
        COCO17_SKELETON,
        Coco17Annotator,
        load_people_from_json,
    )
except ImportError:
    from manual_coco17_annotator import (
        COCO17_KEYPOINT_NAMES,
        COCO17_SKELETON,
        Coco17Annotator,
        load_people_from_json,
    )


DEFAULT_RESULT_DIR = Path(
    "/home/mulsoap0504/성모 평가 데이터셋/images/아나파 연구원 어깨 사진 데이터/가산/정면/근처/yolo-x + sam3d-body-vith"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_result_images(results_json: Path) -> list[dict[str, Any]]:
    payload = json.loads(results_json.read_text())
    images = payload.get("images")
    if not isinstance(images, list):
        raise ValueError(f"Could not find images list in {results_json}")
    return images


def select_images(
    images: list[dict[str, Any]],
    *,
    image_name: str | None,
    image_index: int | None,
    review_all: bool,
) -> list[dict[str, Any]]:
    if review_all:
        return images

    if image_name:
        target_name = Path(image_name).name
        selected = [
            item
            for item in images
            if Path(str(item.get("filename", ""))).name == target_name
        ]
        if not selected:
            raise ValueError(f"Could not find image filename in results.json: {target_name}")
        return selected

    if image_index is not None:
        for item in images:
            if int(item.get("image_index", -1)) == image_index:
                return [item]
        if 0 <= image_index < len(images):
            return [images[image_index]]
        raise ValueError(f"image_index {image_index} is out of range for {len(images)} images")

    return [images[0]]


def original_image_path(result_dir: Path, filename: str) -> Path:
    image_path = result_dir.parent / "원본" / filename
    if image_path.exists():
        return image_path

    matches = [
        path
        for path in sorted((result_dir.parent / "원본").iterdir())
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.stem == Path(filename).stem
    ]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find original image for {filename}")


def person_payload(person_id: int, keypoints: list[list[float]]) -> dict[str, Any]:
    coco_keypoints: list[float] = []
    keypoints_2d: list[list[float]] = []
    visibility: list[int] = []
    for point in keypoints:
        x = float(point[0]) if len(point) > 0 else 0.0
        y = float(point[1]) if len(point) > 1 else 0.0
        v = int(point[2]) if len(point) > 2 else (2 if x > 0 and y > 0 else 0)
        if v > 0 and x > 0 and y > 0:
            keypoints_2d.append([x, y])
            coco_keypoints.extend([x, y, float(v)])
            visibility.append(v)
        else:
            keypoints_2d.append([0.0, 0.0])
            coco_keypoints.extend([0.0, 0.0, 0.0])
            visibility.append(0)

    return {
        "person_id": person_id,
        "keypoints_2d": keypoints_2d,
        "coco_keypoints": coco_keypoints,
        "visibility": visibility,
        "num_keypoints": sum(1 for item in visibility if item > 0),
    }


def save_corrected_json(item: dict[str, Any], people: list[list[list[float]]]) -> Path:
    output_path = Path(item["output_path"])
    filtered_people = [
        person
        for person in people
        if any(len(point) >= 3 and int(point[2]) > 0 and point[0] > 0 and point[1] > 0 for point in person)
    ]
    payload = {
        "filename": item["filename"],
        "image_path": item["image_path"],
        "width": item["width"],
        "height": item["height"],
        "keypoint_set": "coco17",
        "people_count": len(filtered_people),
        "people": [
            person_payload(person_id, keypoints)
            for person_id, keypoints in enumerate(filtered_people, start=1)
        ],
        "annotation": {
            "source": "web_existing_sam3d_reviewer",
            "initial_json": item["results_json"],
            "initial_image_name": item["filename"],
            "initial_image_index": item["image_index"],
            "keypoint_names": COCO17_KEYPOINT_NAMES,
            "visibility": {
                "0": "not labeled",
                "1": "labeled but not visible",
                "2": "visible",
            },
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return output_path


def build_review_items(
    *,
    result_dir: Path,
    results_json: Path,
    selected_images: list[dict[str, Any]],
    output_dir: Path,
) -> list[dict[str, Any]]:
    items = []
    for item in selected_images:
        filename = str(item.get("filename", ""))
        image_index = int(item.get("image_index", 0))
        image_path = original_image_path(result_dir, filename)
        output_path = output_dir / f"{Path(filename).stem}.json"
        source_json = output_path if output_path.exists() else results_json
        people = load_people_from_json(
            source_json,
            image_name=filename,
            image_index=image_index,
        )
        items.append(
            {
                "filename": filename,
                "image_index": image_index,
                "image_path": str(image_path),
                "output_path": str(output_path),
                "results_json": str(results_json),
                "width": int(item.get("width", 0)),
                "height": int(item.get("height", 0)),
                "people": people,
            }
        )
    return items


def web_html() -> bytes:
    return WEB_HTML.encode("utf-8")


def start_web_server(items: list[dict[str, Any]], host: str, port: int) -> None:
    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, status: int = 200) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = web_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/state":
                public_items = []
                for idx, item in enumerate(items):
                    public_items.append(
                        {
                            "index": idx,
                            "filename": item["filename"],
                            "image_index": item["image_index"],
                            "image_url": f"/image/{idx}",
                            "output_path": item["output_path"],
                            "width": item["width"],
                            "height": item["height"],
                            "people": item["people"],
                        }
                    )
                self._send_json(
                    {
                        "keypoint_names": COCO17_KEYPOINT_NAMES,
                        "skeleton": COCO17_SKELETON,
                        "items": public_items,
                    }
                )
                return

            if parsed.path.startswith("/image/"):
                try:
                    idx = int(parsed.path.rsplit("/", 1)[1])
                    image_path = Path(items[idx]["image_path"])
                    body = image_path.read_bytes()
                except Exception as exc:
                    self._send_text(str(exc), status=404)
                    return

                content_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self._send_text("Not found", status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/save":
                self._send_text("Not found", status=404)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                idx = int(payload["item_index"])
                people = payload["people"]
                output_path = save_corrected_json(items[idx], people)
                items[idx]["people"] = people
                self._send_json({"ok": True, "output_path": str(output_path)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)

    server = ThreadingHTTPServer((host, port), ReviewHandler)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}"
    print(f"Open this URL in a browser: {url}", flush=True)
    print("Press Ctrl+C in this terminal to stop the reviewer.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped reviewer.", flush=True)
    finally:
        server.server_close()


def run_cv2_reviewer(
    *,
    selected_images: list[dict[str, Any]],
    result_dir: Path,
    results_json: Path,
    output_dir: Path,
    max_display_width: int,
    max_display_height: int,
    show_labels: bool,
) -> None:
    for item in selected_images:
        filename = str(item.get("filename", ""))
        image_index = int(item.get("image_index", 0))
        image_path = original_image_path(result_dir, filename)
        output_path = output_dir / f"{Path(filename).stem}.json"

        print(f"Reviewing {image_index}: {filename}")
        print(f"Original image: {image_path}")
        print(f"Output JSON: {output_path}")
        annotator = Coco17Annotator(
            image_path=image_path,
            output_path=output_path,
            input_json_path=results_json,
            input_image_name=filename,
            input_image_index=image_index,
            max_display_width=max_display_width,
            max_display_height=max_display_height,
            show_labels=show_labels,
        )
        annotator.run()
        if not annotator.saved:
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review and correct an existing yolo-* + sam3d-body-vith results.json."
    )
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR))
    parser.add_argument("--image-name", default=None)
    parser.add_argument("--image-index", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="Review every image in results.json sequentially.")
    parser.add_argument("--list", action="store_true", help="List images in results.json and exit.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where corrected per-image JSON files are written. Defaults to result-dir/manual_corrections.",
    )
    parser.add_argument("--ui", choices=["web", "cv2"], default="web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-display-width", type=int, default=1200)
    parser.add_argument("--max-display-height", type=int, default=900)
    parser.add_argument("--hide-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    results_json = result_dir / "results.json"
    if not results_json.exists():
        raise FileNotFoundError(results_json)

    images = load_result_images(results_json)
    if args.list:
        for item in images:
            print(f"{item.get('image_index')}: {item.get('filename')}")
        return

    selected_images = select_images(
        images,
        image_name=args.image_name,
        image_index=args.image_index,
        review_all=args.all,
    )
    output_dir = Path(args.output_dir) if args.output_dir else result_dir / "manual_corrections"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ui == "cv2":
        run_cv2_reviewer(
            selected_images=selected_images,
            result_dir=result_dir,
            results_json=results_json,
            output_dir=output_dir,
            max_display_width=args.max_display_width,
            max_display_height=args.max_display_height,
            show_labels=not args.hide_labels,
        )
        return

    items = build_review_items(
        result_dir=result_dir,
        results_json=results_json,
        selected_images=selected_images,
        output_dir=output_dir,
    )
    for item in items:
        print(f"Loaded {item['image_index']}: {item['filename']}")
        print(f"Output JSON: {item['output_path']}")
    start_web_server(items, host=args.host, port=args.port)


WEB_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>COCO17 Keypoint Reviewer</title>
  <style>
    body {
      margin: 0;
      background: #17191d;
      color: #f3f3f3;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      padding: 10px 12px;
      background: #24272d;
      border-bottom: 1px solid #3a3d45;
      position: sticky;
      top: 0;
      z-index: 10;
    }
    button, select {
      height: 32px;
      border: 1px solid #535863;
      background: #30343c;
      color: #f3f3f3;
      border-radius: 4px;
      padding: 0 10px;
      font: inherit;
    }
    button:hover, select:hover {
      background: #3a3f49;
    }
    .status {
      padding: 8px 12px;
      color: #cfd3dc;
      font-size: 14px;
      min-height: 20px;
    }
    .canvas-wrap {
      padding: 0 12px 12px;
      overflow: auto;
    }
    canvas {
      background: #0b0c0f;
      display: block;
      cursor: crosshair;
      max-width: 100%;
    }
    .hint {
      color: #aeb5c2;
      font-size: 13px;
    }
  </style>
</head>
<body>
  <div class="toolbar">
    <button id="prevImage">Prev Image</button>
    <button id="nextImage">Next Image</button>
    <select id="imageSelect"></select>
    <select id="personSelect"></select>
    <select id="keypointSelect"></select>
    <button id="addPerson">Add Person</button>
    <button id="deletePerson">Delete Person</button>
    <button id="missing">Missing</button>
    <button id="toggleVisibility">Toggle v</button>
    <button id="labels">Labels</button>
    <button id="undo">Undo</button>
    <button id="save">Save</button>
    <button id="saveNext">Save + Next</button>
  </div>
  <div class="status" id="status"></div>
  <div class="status hint">
    Left click moves selected keypoint. Shift+left marks occluded. Ctrl+left selects nearest keypoint.
    Right click or M marks missing. [ / ] changes keypoint. , / . changes person. S saves.
  </div>
  <div class="canvas-wrap"><canvas id="canvas"></canvas></div>
  <script>
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const imageSelect = document.getElementById("imageSelect");
    const personSelect = document.getElementById("personSelect");
    const keypointSelect = document.getElementById("keypointSelect");
    let state = null;
    let itemIndex = 0;
    let personIndex = 0;
    let keypointIndex = 0;
    let showLabels = true;
    let img = new Image();
    let scale = 1;
    let history = [];

    const colors = ["#ff6347", "#3cb371", "#1e90ff", "#ffd700", "#ba55d3", "#00ced1", "#ff8c00", "#dc143c"];

    function currentItem() { return state.items[itemIndex]; }
    function currentPeople() { return currentItem().people; }
    function currentPerson() { return currentPeople()[personIndex]; }

    function normalizePeople() {
      for (const item of state.items) {
        if (!Array.isArray(item.people) || item.people.length === 0) {
          item.people = [emptyPerson()];
        }
        item.people = item.people.map(person => {
          const next = emptyPerson();
          for (let i = 0; i < Math.min(person.length, 17); i++) {
            const p = person[i] || [0, 0, 0];
            next[i] = [Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0];
          }
          return next;
        });
      }
    }

    function emptyPerson() {
      return Array.from({length: 17}, () => [0, 0, 0]);
    }

    function pointIsVisible(p) {
      return p && p[2] > 0 && p[0] > 0 && p[1] > 0;
    }

    function setStatus(text) {
      statusEl.textContent = text;
    }

    function fitCanvas() {
      if (!img.naturalWidth || !img.naturalHeight) return;
      const maxW = Math.max(320, window.innerWidth - 24);
      const maxH = Math.max(320, window.innerHeight - 142);
      scale = Math.min(1, maxW / img.naturalWidth, maxH / img.naturalHeight);
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
    }

    function draw() {
      if (!state || !img.complete || !img.naturalWidth) return;
      fitCanvas();
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.font = "12px system-ui";

      currentPeople().forEach((person, pIdx) => {
        const color = colors[pIdx % colors.length];
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        for (const edge of state.skeleton) {
          const a = person[edge[0]];
          const b = person[edge[1]];
          if (pointIsVisible(a) && pointIsVisible(b)) {
            ctx.beginPath();
            ctx.moveTo(a[0] * scale, a[1] * scale);
            ctx.lineTo(b[0] * scale, b[1] * scale);
            ctx.stroke();
          }
        }
        person.forEach((point, kIdx) => {
          if (!pointIsVisible(point)) return;
          const selected = pIdx === personIndex && kIdx === keypointIndex;
          ctx.beginPath();
          ctx.fillStyle = point[2] === 1 ? "#ffd447" : color;
          ctx.strokeStyle = selected ? "#ffffff" : ctx.fillStyle;
          ctx.lineWidth = selected ? 3 : 1;
          ctx.arc(point[0] * scale, point[1] * scale, selected ? 7 : 4, 0, Math.PI * 2);
          ctx.fill();
          if (selected) ctx.stroke();
          if (showLabels) {
            ctx.fillStyle = selected ? "#ffffff" : color;
            ctx.fillText(`${kIdx}:${state.keypoint_names[kIdx]}`, point[0] * scale + 7, point[1] * scale - 7);
          }
        });
      });
      updateStatus();
    }

    function updateStatus(extra = "") {
      const item = currentItem();
      const point = currentPerson()[keypointIndex];
      const name = state.keypoint_names[keypointIndex];
      const saved = extra ? ` | ${extra}` : "";
      setStatus(`${item.image_index}: ${item.filename} | person ${personIndex + 1}/${currentPeople().length} | ${keypointIndex}:${name} | v=${Math.round(point[2] || 0)} | output: ${item.output_path}${saved}`);
    }

    function rebuildControls() {
      imageSelect.innerHTML = "";
      state.items.forEach((item, idx) => {
        const opt = document.createElement("option");
        opt.value = idx;
        opt.textContent = `${item.image_index}: ${item.filename}`;
        imageSelect.appendChild(opt);
      });
      keypointSelect.innerHTML = "";
      state.keypoint_names.forEach((name, idx) => {
        const opt = document.createElement("option");
        opt.value = idx;
        opt.textContent = `${idx}: ${name}`;
        keypointSelect.appendChild(opt);
      });
      refreshPersonControl();
    }

    function refreshPersonControl() {
      personSelect.innerHTML = "";
      currentPeople().forEach((_, idx) => {
        const opt = document.createElement("option");
        opt.value = idx;
        opt.textContent = `person ${idx + 1}`;
        personSelect.appendChild(opt);
      });
      personIndex = Math.min(personIndex, currentPeople().length - 1);
      personSelect.value = personIndex;
      keypointSelect.value = keypointIndex;
      imageSelect.value = itemIndex;
    }

    function loadImage(index) {
      itemIndex = Math.max(0, Math.min(index, state.items.length - 1));
      personIndex = 0;
      keypointIndex = 0;
      history = [];
      const item = currentItem();
      img = new Image();
      img.onload = () => {
        refreshPersonControl();
        draw();
      };
      img.src = `${item.image_url}?t=${Date.now()}`;
    }

    function canvasPoint(event) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: (event.clientX - rect.left) / scale,
        y: (event.clientY - rect.top) / scale
      };
    }

    function pushHistory() {
      history.push(JSON.parse(JSON.stringify(currentPeople())));
      if (history.length > 50) history.shift();
    }

    function setSelectedPoint(x, y, visibility) {
      pushHistory();
      currentPerson()[keypointIndex] = [
        Math.max(0, Math.min(img.naturalWidth - 1, x)),
        Math.max(0, Math.min(img.naturalHeight - 1, y)),
        visibility
      ];
      draw();
    }

    function selectNearest(x, y) {
      let best = null;
      currentPeople().forEach((person, pIdx) => {
        person.forEach((point, kIdx) => {
          if (!pointIsVisible(point)) return;
          const dx = point[0] - x;
          const dy = point[1] - y;
          const d = Math.sqrt(dx * dx + dy * dy);
          if (!best || d < best.d) best = {d, pIdx, kIdx};
        });
      });
      if (best) {
        personIndex = best.pIdx;
        keypointIndex = best.kIdx;
        refreshPersonControl();
        draw();
      }
    }

    async function saveCurrent() {
      const response = await fetch("/save", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({item_index: itemIndex, people: currentPeople()})
      });
      const payload = await response.json();
      if (!payload.ok) throw new Error(payload.error || "save failed");
      updateStatus(`saved ${payload.output_path}`);
    }

    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("mousedown", event => {
      const p = canvasPoint(event);
      if (event.button === 2) {
        setSelectedPoint(0, 0, 0);
        return;
      }
      if (event.ctrlKey || event.metaKey) {
        selectNearest(p.x, p.y);
        return;
      }
      setSelectedPoint(p.x, p.y, event.shiftKey ? 1 : 2);
    });

    window.addEventListener("resize", draw);
    window.addEventListener("keydown", async event => {
      if (event.target.tagName === "SELECT") return;
      if (event.key === "]" || event.key === "Tab") {
        event.preventDefault();
        keypointIndex = (keypointIndex + 1) % 17;
      } else if (event.key === "[") {
        keypointIndex = (keypointIndex + 16) % 17;
      } else if (event.key === ".") {
        personIndex = (personIndex + 1) % currentPeople().length;
      } else if (event.key === ",") {
        personIndex = (personIndex + currentPeople().length - 1) % currentPeople().length;
      } else if (event.key.toLowerCase() === "m") {
        setSelectedPoint(0, 0, 0);
      } else if (event.key.toLowerCase() === "v") {
        const p = currentPerson()[keypointIndex];
        if (pointIsVisible(p)) setSelectedPoint(p[0], p[1], p[2] === 2 ? 1 : 2);
      } else if (event.key.toLowerCase() === "l") {
        showLabels = !showLabels;
      } else if (event.key.toLowerCase() === "u") {
        if (history.length) currentItem().people = history.pop();
      } else if (event.key.toLowerCase() === "s") {
        await saveCurrent();
      } else {
        return;
      }
      refreshPersonControl();
      draw();
    });

    document.getElementById("prevImage").onclick = () => loadImage(itemIndex - 1);
    document.getElementById("nextImage").onclick = () => loadImage(itemIndex + 1);
    document.getElementById("addPerson").onclick = () => {
      pushHistory();
      currentPeople().push(emptyPerson());
      personIndex = currentPeople().length - 1;
      refreshPersonControl();
      draw();
    };
    document.getElementById("deletePerson").onclick = () => {
      pushHistory();
      currentPeople().splice(personIndex, 1);
      if (!currentPeople().length) currentPeople().push(emptyPerson());
      personIndex = Math.min(personIndex, currentPeople().length - 1);
      refreshPersonControl();
      draw();
    };
    document.getElementById("missing").onclick = () => setSelectedPoint(0, 0, 0);
    document.getElementById("toggleVisibility").onclick = () => {
      const p = currentPerson()[keypointIndex];
      if (pointIsVisible(p)) setSelectedPoint(p[0], p[1], p[2] === 2 ? 1 : 2);
    };
    document.getElementById("labels").onclick = () => {
      showLabels = !showLabels;
      draw();
    };
    document.getElementById("undo").onclick = () => {
      if (history.length) currentItem().people = history.pop();
      refreshPersonControl();
      draw();
    };
    document.getElementById("save").onclick = () => saveCurrent().catch(err => alert(err.message));
    document.getElementById("saveNext").onclick = async () => {
      try {
        await saveCurrent();
        loadImage(itemIndex + 1);
      } catch (err) {
        alert(err.message);
      }
    };
    imageSelect.onchange = () => loadImage(Number(imageSelect.value));
    personSelect.onchange = () => {
      personIndex = Number(personSelect.value);
      draw();
    };
    keypointSelect.onchange = () => {
      keypointIndex = Number(keypointSelect.value);
      draw();
    };

    fetch("/state")
      .then(response => response.json())
      .then(payload => {
        state = payload;
        normalizePeople();
        rebuildControls();
        loadImage(0);
      })
      .catch(err => setStatus(err.message));
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
