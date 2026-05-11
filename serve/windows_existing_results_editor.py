from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


COCO17_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
COCO17_SKELETON = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_RESULT_FOLDER_NAME = "yolo-x + sam3d-body-vith"


def empty_person() -> list[list[float]]:
    return [[0.0, 0.0, 0.0] for _ in COCO17_KEYPOINT_NAMES]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_result_images(results_payload: dict[str, Any]) -> list[dict[str, Any]]:
    images = results_payload.get("images")
    if not isinstance(images, list):
        raise ValueError("results.json must contain an images list")
    return images


def discover_result_dirs(parent_dir: Path, result_folder_name: str) -> list[Path]:
    result_dirs = [
        path
        for path in sorted(parent_dir.rglob(result_folder_name))
        if path.is_dir() and (path / "results.json").exists()
    ]
    if not result_dirs:
        raise FileNotFoundError(
            f"Could not find any {result_folder_name}/results.json under {parent_dir}"
        )
    return result_dirs


def select_images(
    images: list[dict[str, Any]],
    *,
    image_name: str | None,
    image_index: int | None,
    review_all: bool,
) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(images))
    if review_all:
        return indexed

    if image_name:
        target_name = Path(image_name).name
        selected = [
            item
            for item in indexed
            if Path(str(item[1].get("filename", ""))).name == target_name
        ]
        if not selected:
            raise ValueError(f"Could not find image filename in results.json: {target_name}")
        return selected

    if image_index is not None:
        for item in indexed:
            if int(item[1].get("image_index", -1)) == image_index:
                return [item]
        if 0 <= image_index < len(images):
            return [indexed[image_index]]
        raise ValueError(f"image_index {image_index} is out of range for {len(images)} images")

    return [indexed[0]]


def original_image_path(original_dir: Path, filename: str) -> Path:
    image_path = original_dir / filename
    if image_path.exists():
        return image_path

    stem = Path(filename).stem
    matches = [
        path
        for path in sorted(original_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.stem == stem
    ]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find original image for {filename} under {original_dir}")


def normalize_people(raw_people: Any) -> list[list[list[float]]]:
    if not isinstance(raw_people, list):
        return []

    people = []
    for raw_person in raw_people:
        if not isinstance(raw_person, dict):
            continue
        person = empty_person()

        coco_keypoints = raw_person.get("coco_keypoints")
        if isinstance(coco_keypoints, list) and len(coco_keypoints) >= 51:
            for idx in range(len(COCO17_KEYPOINT_NAMES)):
                x = float(coco_keypoints[idx * 3])
                y = float(coco_keypoints[idx * 3 + 1])
                v = int(coco_keypoints[idx * 3 + 2])
                person[idx] = [round(x, 2), round(y, 2), float(v)]
            people.append(person)
            continue

        keypoints_2d = raw_person.get("keypoints_2d")
        if not isinstance(keypoints_2d, list):
            continue
        visibility = raw_person.get("visibility")
        if not isinstance(visibility, list) or len(visibility) < len(COCO17_KEYPOINT_NAMES):
            visibility = []

        for idx, point in enumerate(keypoints_2d[: len(COCO17_KEYPOINT_NAMES)]):
            if not isinstance(point, list) or len(point) < 2:
                continue
            x = float(point[0])
            y = float(point[1])
            v = int(visibility[idx]) if visibility else (2 if x > 0 and y > 0 else 0)
            person[idx] = [round(x, 2), round(y, 2), float(v)]
        people.append(person)

    return people or [empty_person()]


def people_to_payload(people: list[list[list[float]]]) -> list[dict[str, Any]]:
    payload_people = []
    for person_id, person in enumerate(people, start=1):
        keypoints_2d: list[list[float]] = []
        coco_keypoints: list[float] = []
        visibility: list[int] = []
        for point in person:
            x = float(point[0]) if len(point) > 0 else 0.0
            y = float(point[1]) if len(point) > 1 else 0.0
            v = int(point[2]) if len(point) > 2 else 0
            if v > 0 and x > 0 and y > 0:
                keypoints_2d.append([x, y])
                coco_keypoints.extend([x, y, float(v)])
                visibility.append(v)
            else:
                keypoints_2d.append([0.0, 0.0])
                coco_keypoints.extend([0.0, 0.0, 0.0])
                visibility.append(0)

        if sum(1 for item in visibility if item > 0) == 0:
            continue
        payload_people.append(
            {
                "person_id": person_id,
                "keypoints_2d": keypoints_2d,
                "coco_keypoints": coco_keypoints,
                "visibility": visibility,
                "num_keypoints": sum(1 for item in visibility if item > 0),
            }
        )
    return payload_people


def merge_into_result_people(
    original_people: list[Any],
    edited_people: list[list[list[float]]],
) -> list[dict[str, Any]]:
    replacement = people_to_payload(edited_people)
    merged = []
    for idx, person in enumerate(replacement):
        base = original_people[idx].copy() if idx < len(original_people) and isinstance(original_people[idx], dict) else {}
        base.update(person)
        merged.append(base)
    return merged


def corrected_output_path(output_dir: Path, filename: str) -> Path:
    return output_dir / f"{Path(filename).stem}.json"


def resolve_output_dir(
    *,
    base_output_dir: Path | None,
    result_dir: Path,
    parent_dir: Path | None,
) -> Path:
    if base_output_dir is None:
        return result_dir / "manual_corrections"
    if parent_dir is None:
        return base_output_dir

    try:
        relative_parent = result_dir.parent.relative_to(parent_dir)
    except ValueError:
        relative_parent = Path(result_dir.parent.name)
    return base_output_dir / relative_parent / result_dir.name


def build_items(
    *,
    results_payload: dict[str, Any],
    results_json: Path,
    result_dir: Path,
    original_dir: Path,
    output_dir: Path,
    selected_images: list[tuple[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    items = []
    for payload_index, image_payload in selected_images:
        filename = str(image_payload.get("filename", ""))
        image_path = original_image_path(original_dir, filename)
        output_path = corrected_output_path(output_dir, filename)

        if output_path.exists():
            people = normalize_people(load_json(output_path).get("people"))
        else:
            people = normalize_people(image_payload.get("people"))

        items.append(
            {
                "payload_index": payload_index,
                "filename": filename,
                "image_index": int(image_payload.get("image_index", payload_index)),
                "image_path": str(image_path),
                "output_path": str(output_path),
                "results_json": str(results_json),
                "result_dir": str(result_dir),
                "width": int(image_payload.get("width", 0)),
                "height": int(image_payload.get("height", 0)),
                "people": people,
                "original_people": image_payload.get("people", []),
            }
        )
    return items


def save_item(
    *,
    item: dict[str, Any],
    people: list[list[list[float]]],
    result_contexts: dict[str, dict[str, Any]],
    update_results_json: bool,
) -> dict[str, str]:
    results_json = Path(item["results_json"])
    corrected_people = people_to_payload(people)
    sidecar_payload = {
        "filename": item["filename"],
        "image_path": item["image_path"],
        "width": item["width"],
        "height": item["height"],
        "keypoint_set": "coco17",
        "people_count": len(corrected_people),
        "people": corrected_people,
        "annotation": {
            "source": "windows_existing_results_editor",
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
    sidecar_path = Path(item["output_path"])
    write_json(sidecar_path, sidecar_payload)

    outputs = {"sidecar": str(sidecar_path)}
    if update_results_json:
        context = result_contexts[str(results_json)]
        results_payload = context["payload"]
        backup_path = results_json.with_suffix(results_json.suffix + ".bak")
        if not backup_path.exists():
            shutil.copy2(results_json, backup_path)
        images = load_result_images(results_payload)
        payload_index = int(item["payload_index"])
        merged_people = merge_into_result_people(item.get("original_people", []), people)
        images[payload_index]["people"] = merged_people
        images[payload_index]["people_count"] = len(merged_people)
        images[payload_index]["manual_correction"] = {
            "source": "windows_existing_results_editor",
            "sidecar_json": str(sidecar_path),
        }
        write_json(results_json, results_payload)
        outputs["results_json"] = str(results_json)
        outputs["backup"] = str(backup_path)
    return outputs


def start_server(
    *,
    items: list[dict[str, Any]],
    result_contexts: dict[str, dict[str, Any]],
    update_results_json: bool,
    host: str,
    port: int,
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_text(self, text: str, status: int = 200) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = WEB_HTML.encode("utf-8")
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
                            "result_dir": item["result_dir"],
                            "image_url": f"/image/{idx}",
                            "output_path": item["output_path"],
                            "width": item["width"],
                            "height": item["height"],
                            "people": item["people"],
                        }
                    )
                self.send_json(
                    {
                        "keypoint_names": COCO17_KEYPOINT_NAMES,
                        "skeleton": COCO17_SKELETON,
                        "items": public_items,
                        "update_results_json": update_results_json,
                    }
                )
                return

            if parsed.path.startswith("/image/"):
                try:
                    idx = int(parsed.path.rsplit("/", 1)[1])
                    image_path = Path(items[idx]["image_path"])
                    body = image_path.read_bytes()
                except Exception as exc:
                    self.send_text(str(exc), status=404)
                    return
                content_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_text("Not found", status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/save":
                self.send_text("Not found", status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                idx = int(payload["item_index"])
                people = payload["people"]
                outputs = save_item(
                    item=items[idx],
                    people=people,
                    result_contexts=result_contexts,
                    update_results_json=update_results_json,
                )
                items[idx]["people"] = people
                self.send_json({"ok": True, "outputs": outputs})
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}"
    print(f"Open this URL in a browser: {url}", flush=True)
    print("Press Ctrl+C in this terminal to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Windows-friendly browser editor for existing SAM3D COCO17 results.json."
    )
    parser.add_argument("--result-dir", default=None, help="Single folder containing results.json.")
    parser.add_argument(
        "--parent-dir",
        default=None,
        help="Parent folder. All descendant yolo-x + sam3d-body-vith folders are loaded.",
    )
    parser.add_argument("--result-folder-name", default=DEFAULT_RESULT_FOLDER_NAME)
    parser.add_argument(
        "--original-dir",
        default=None,
        help="Folder containing original images. Defaults to sibling folder named 원본.",
    )
    parser.add_argument("--image-name", default=None)
    parser.add_argument("--image-index", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Sidecar correction output folder. Defaults to result-dir/manual_corrections.",
    )
    parser.add_argument(
        "--update-results-json",
        action="store_true",
        help="Also write corrected keypoints back into results.json after creating results.json.bak.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.parent_dir:
        parent_dir = Path(args.parent_dir)
        result_dirs = discover_result_dirs(parent_dir, args.result_folder_name)
    elif args.result_dir:
        parent_dir = None
        result_dirs = [Path(args.result_dir)]
    else:
        raise ValueError("Pass either --result-dir or --parent-dir")

    base_output_dir = Path(args.output_dir) if args.output_dir else None
    result_contexts: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []

    for result_dir in result_dirs:
        results_json = result_dir / "results.json"
        if not results_json.exists():
            raise FileNotFoundError(results_json)

        original_dir = Path(args.original_dir) if args.original_dir else result_dir.parent / "원본"
        if not original_dir.exists():
            raise FileNotFoundError(original_dir)

        results_payload = load_json(results_json)
        images = load_result_images(results_payload)
        result_contexts[str(results_json)] = {
            "payload": results_payload,
            "result_dir": str(result_dir),
        }

        if args.list:
            print(result_dir)
            for image in images:
                print(f"  {image.get('image_index')}: {image.get('filename')}")
            continue

        review_all = args.all or bool(args.parent_dir and not args.image_name and args.image_index is None)
        selected = select_images(
            images,
            image_name=args.image_name,
            image_index=args.image_index,
            review_all=review_all,
        )
        output_dir = resolve_output_dir(
            base_output_dir=base_output_dir,
            result_dir=result_dir,
            parent_dir=parent_dir,
        )
        items.extend(
            build_items(
                results_payload=results_payload,
                results_json=results_json,
                result_dir=result_dir,
                original_dir=original_dir,
                output_dir=output_dir,
                selected_images=selected,
            )
        )

    if args.list:
        return

    for item in items:
        print(f"Loaded {item['image_index']}: {item['filename']}")
        print(f"Result dir: {item['result_dir']}")
        print(f"Original: {item['image_path']}")
        print(f"Sidecar output: {item['output_path']}")
    if args.update_results_json:
        print("In-place update enabled. Each edited results.json gets a .bak backup first.")
    start_server(
        items=items,
        result_contexts=result_contexts,
        update_results_json=args.update_results_json,
        host=args.host,
        port=args.port,
    )


WEB_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>COCO17 Results Editor</title>
  <style>
    body { margin: 0; background: #17191d; color: #f3f3f3; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 12px; background: #24272d; border-bottom: 1px solid #3a3d45; position: sticky; top: 0; z-index: 10; }
    button, select { height: 32px; border: 1px solid #535863; background: #30343c; color: #f3f3f3; border-radius: 4px; padding: 0 10px; font: inherit; }
    button:hover, select:hover { background: #3a3f49; }
    .status { padding: 8px 12px; color: #cfd3dc; font-size: 14px; min-height: 20px; }
    .hint { color: #aeb5c2; font-size: 13px; }
    .canvas-wrap { padding: 0 12px 12px; overflow: auto; }
    canvas { background: #0b0c0f; display: block; cursor: crosshair; max-width: 100%; }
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
    let state = null, itemIndex = 0, personIndex = 0, keypointIndex = 0, showLabels = true;
    let img = new Image(), scale = 1, history = [];
    const colors = ["#ff6347", "#3cb371", "#1e90ff", "#ffd700", "#ba55d3", "#00ced1", "#ff8c00", "#dc143c"];
    function currentItem() { return state.items[itemIndex]; }
    function currentPeople() { return currentItem().people; }
    function currentPerson() { return currentPeople()[personIndex]; }
    function shortResultDir(path) {
      return String(path || "").split(/[\\/]/).slice(-5).join("/");
    }
    function emptyPerson() { return Array.from({length: 17}, () => [0, 0, 0]); }
    function pointIsVisible(p) { return p && p[2] > 0 && p[0] > 0 && p[1] > 0; }
    function normalizePeople() {
      for (const item of state.items) {
        if (!Array.isArray(item.people) || item.people.length === 0) item.people = [emptyPerson()];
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
    function setStatus(text) { statusEl.textContent = text; }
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
        ctx.strokeStyle = color; ctx.fillStyle = color;
        for (const edge of state.skeleton) {
          const a = person[edge[0]], b = person[edge[1]];
          if (pointIsVisible(a) && pointIsVisible(b)) {
            ctx.beginPath(); ctx.moveTo(a[0] * scale, a[1] * scale); ctx.lineTo(b[0] * scale, b[1] * scale); ctx.stroke();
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
          ctx.fill(); if (selected) ctx.stroke();
          if (showLabels) {
            ctx.fillStyle = selected ? "#ffffff" : color;
            ctx.fillText(`${kIdx}:${state.keypoint_names[kIdx]}`, point[0] * scale + 7, point[1] * scale - 7);
          }
        });
      });
      updateStatus();
    }
    function updateStatus(extra = "") {
      const item = currentItem(), point = currentPerson()[keypointIndex], name = state.keypoint_names[keypointIndex];
      const mode = state.update_results_json ? "updates results.json + sidecar" : "sidecar only";
      setStatus(`${shortResultDir(item.result_dir)} | ${item.image_index}: ${item.filename} | person ${personIndex + 1}/${currentPeople().length} | ${keypointIndex}:${name} | v=${Math.round(point[2] || 0)} | ${mode}${extra ? " | " + extra : ""}`);
    }
    function rebuildControls() {
      imageSelect.innerHTML = "";
      state.items.forEach((item, idx) => { const opt = document.createElement("option"); opt.value = idx; opt.textContent = `${shortResultDir(item.result_dir)} | ${item.image_index}: ${item.filename}`; imageSelect.appendChild(opt); });
      keypointSelect.innerHTML = "";
      state.keypoint_names.forEach((name, idx) => { const opt = document.createElement("option"); opt.value = idx; opt.textContent = `${idx}: ${name}`; keypointSelect.appendChild(opt); });
      refreshPersonControl();
    }
    function refreshPersonControl() {
      personSelect.innerHTML = "";
      currentPeople().forEach((_, idx) => { const opt = document.createElement("option"); opt.value = idx; opt.textContent = `person ${idx + 1}`; personSelect.appendChild(opt); });
      personIndex = Math.min(personIndex, currentPeople().length - 1);
      personSelect.value = personIndex; keypointSelect.value = keypointIndex; imageSelect.value = itemIndex;
    }
    function loadImage(index) {
      itemIndex = Math.max(0, Math.min(index, state.items.length - 1)); personIndex = 0; keypointIndex = 0; history = [];
      const item = currentItem(); img = new Image();
      img.onload = () => { refreshPersonControl(); draw(); };
      img.src = `${item.image_url}?t=${Date.now()}`;
    }
    function canvasPoint(event) {
      const rect = canvas.getBoundingClientRect();
      return {x: (event.clientX - rect.left) / scale, y: (event.clientY - rect.top) / scale};
    }
    function pushHistory() { history.push(JSON.parse(JSON.stringify(currentPeople()))); if (history.length > 50) history.shift(); }
    function setSelectedPoint(x, y, visibility) {
      pushHistory();
      currentPerson()[keypointIndex] = [Math.max(0, Math.min(img.naturalWidth - 1, x)), Math.max(0, Math.min(img.naturalHeight - 1, y)), visibility];
      draw();
    }
    function selectNearest(x, y) {
      let best = null;
      currentPeople().forEach((person, pIdx) => person.forEach((point, kIdx) => {
        if (!pointIsVisible(point)) return;
        const dx = point[0] - x, dy = point[1] - y, d = Math.sqrt(dx * dx + dy * dy);
        if (!best || d < best.d) best = {d, pIdx, kIdx};
      }));
      if (best) { personIndex = best.pIdx; keypointIndex = best.kIdx; refreshPersonControl(); draw(); }
    }
    async function saveCurrent() {
      const response = await fetch("/save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({item_index: itemIndex, people: currentPeople()})});
      const payload = await response.json();
      if (!payload.ok) throw new Error(payload.error || "save failed");
      updateStatus(`saved ${JSON.stringify(payload.outputs)}`);
    }
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("mousedown", event => {
      const p = canvasPoint(event);
      if (event.button === 2) { setSelectedPoint(0, 0, 0); return; }
      if (event.ctrlKey || event.metaKey) { selectNearest(p.x, p.y); return; }
      setSelectedPoint(p.x, p.y, event.shiftKey ? 1 : 2);
    });
    window.addEventListener("resize", draw);
    window.addEventListener("keydown", async event => {
      if (event.target.tagName === "SELECT") return;
      if (event.key === "]" || event.key === "Tab") { event.preventDefault(); keypointIndex = (keypointIndex + 1) % 17; }
      else if (event.key === "[") keypointIndex = (keypointIndex + 16) % 17;
      else if (event.key === ".") personIndex = (personIndex + 1) % currentPeople().length;
      else if (event.key === ",") personIndex = (personIndex + currentPeople().length - 1) % currentPeople().length;
      else if (event.key.toLowerCase() === "m") setSelectedPoint(0, 0, 0);
      else if (event.key.toLowerCase() === "v") { const p = currentPerson()[keypointIndex]; if (pointIsVisible(p)) setSelectedPoint(p[0], p[1], p[2] === 2 ? 1 : 2); }
      else if (event.key.toLowerCase() === "l") showLabels = !showLabels;
      else if (event.key.toLowerCase() === "u") { if (history.length) currentItem().people = history.pop(); }
      else if (event.key.toLowerCase() === "s") await saveCurrent();
      else return;
      refreshPersonControl(); draw();
    });
    document.getElementById("prevImage").onclick = () => loadImage(itemIndex - 1);
    document.getElementById("nextImage").onclick = () => loadImage(itemIndex + 1);
    document.getElementById("addPerson").onclick = () => { pushHistory(); currentPeople().push(emptyPerson()); personIndex = currentPeople().length - 1; refreshPersonControl(); draw(); };
    document.getElementById("deletePerson").onclick = () => { pushHistory(); currentPeople().splice(personIndex, 1); if (!currentPeople().length) currentPeople().push(emptyPerson()); personIndex = Math.min(personIndex, currentPeople().length - 1); refreshPersonControl(); draw(); };
    document.getElementById("missing").onclick = () => setSelectedPoint(0, 0, 0);
    document.getElementById("toggleVisibility").onclick = () => { const p = currentPerson()[keypointIndex]; if (pointIsVisible(p)) setSelectedPoint(p[0], p[1], p[2] === 2 ? 1 : 2); };
    document.getElementById("labels").onclick = () => { showLabels = !showLabels; draw(); };
    document.getElementById("undo").onclick = () => { if (history.length) currentItem().people = history.pop(); refreshPersonControl(); draw(); };
    document.getElementById("save").onclick = () => saveCurrent().catch(err => alert(err.message));
    document.getElementById("saveNext").onclick = async () => { try { await saveCurrent(); loadImage(itemIndex + 1); } catch (err) { alert(err.message); } };
    imageSelect.onchange = () => loadImage(Number(imageSelect.value));
    personSelect.onchange = () => { personIndex = Number(personSelect.value); draw(); };
    keypointSelect.onchange = () => { keypointIndex = Number(keypointSelect.value); draw(); };
    fetch("/state").then(response => response.json()).then(payload => { state = payload; normalizePeople(); rebuildControls(); loadImage(0); }).catch(err => setStatus(err.message));
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
