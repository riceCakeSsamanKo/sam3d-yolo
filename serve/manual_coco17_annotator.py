from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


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
PERSON_COLORS_BGR = [
    (71, 99, 255),
    (113, 179, 60),
    (255, 144, 30),
    (0, 215, 255),
    (211, 85, 186),
    (209, 206, 0),
    (0, 140, 255),
    (60, 20, 220),
]


def empty_person() -> list[list[float]]:
    return [[0.0, 0.0, 0.0] for _ in COCO17_KEYPOINT_NAMES]


def is_labeled(point: list[float]) -> bool:
    return int(point[2]) > 0 and point[0] > 0 and point[1] > 0


def _select_image_payload(
    payload: dict[str, Any],
    *,
    image_name: str | None,
    image_index: int | None,
) -> dict[str, Any]:
    images = payload.get("images")
    if not isinstance(images, list):
        return payload

    if image_name:
        target_name = Path(image_name).name
        for image_payload in images:
            if Path(str(image_payload.get("filename", ""))).name == target_name:
                return image_payload
        raise ValueError(f"Could not find image filename in results.json: {target_name}")

    if image_index is not None:
        for image_payload in images:
            if int(image_payload.get("image_index", -1)) == image_index:
                return image_payload
        if 0 <= image_index < len(images):
            return images[image_index]
        raise ValueError(f"image_index {image_index} is out of range for {len(images)} images")

    if len(images) == 1:
        return images[0]
    raise ValueError("results.json has multiple images; pass --image-name or --input-image-index")


def load_people_from_json(
    json_path: Path,
    *,
    image_name: str | None = None,
    image_index: int | None = None,
) -> list[list[list[float]]]:
    payload = json.loads(json_path.read_text())
    payload = _select_image_payload(payload, image_name=image_name, image_index=image_index)
    raw_people = payload.get("people")
    if not isinstance(raw_people, list):
        raise ValueError(f"Could not find people list in {json_path}")

    people: list[list[list[float]]] = []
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
            if visibility:
                v = int(visibility[idx])
            else:
                v = 2 if x > 0 and y > 0 else 0
            person[idx] = [round(x, 2), round(y, 2), float(v)]
        people.append(person)

    return people


class Coco17Annotator:
    def __init__(
        self,
        image_path: Path,
        output_path: Path,
        input_json_path: Path | None,
        input_image_name: str | None,
        input_image_index: int | None,
        max_display_width: int,
        max_display_height: int,
        show_labels: bool,
    ) -> None:
        self.image_path = image_path
        self.output_path = output_path
        self.input_json_path = input_json_path
        self.input_image_name = input_image_name
        self.input_image_index = input_image_index
        self.show_labels = show_labels

        self.image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if self.image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        self.height, self.width = self.image_bgr.shape[:2]
        self.scale = min(
            1.0,
            max_display_width / max(float(self.width), 1.0),
            max_display_height / max(float(self.height), 1.0),
        )
        self.display_width = max(1, int(round(self.width * self.scale)))
        self.display_height = max(1, int(round(self.height * self.scale)))

        self.window_name = "COCO17 correction annotator"
        self.people = self._load_initial_people()
        self.selected_person = 0
        self.selected_keypoint = 0
        self.history: list[tuple[int, int, list[float]]] = []
        self.saved = False

    def _load_initial_people(self) -> list[list[list[float]]]:
        source = self.output_path if self.output_path.exists() else self.input_json_path
        if source is not None and source.exists():
            people = load_people_from_json(
                source,
                image_name=self.input_image_name or self.image_path.name,
                image_index=self.input_image_index,
            )
            if people:
                return people
        return [empty_person()]

    def run(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.display_width, self.display_height)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        while True:
            cv2.imshow(self.window_name, self._render())
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                break
            if key in (ord("s"), ord("S")):
                self._save()
                self.saved = True
            elif key in (ord("f"), ord("F")):
                self._save()
                self.saved = True
                break
            elif key in (ord("]"), ord("\t")):
                self._select_next_keypoint()
            elif key == ord("["):
                self._select_prev_keypoint()
            elif key == ord("."):
                self._select_next_person()
            elif key == ord(","):
                self._select_prev_person()
            elif key in (ord("a"), ord("A")):
                self._add_person()
            elif key in (ord("d"), ord("D")):
                self._delete_selected_person()
            elif key in (ord("m"), ord("M")):
                self._mark_selected_missing()
            elif key in (ord("v"), ord("V")):
                self._toggle_selected_visibility()
            elif key in (ord("u"), ord("U")):
                self._undo()
            elif key in (ord("l"), ord("L")):
                self.show_labels = not self.show_labels

        cv2.destroyWindow(self.window_name)
        if not self.saved:
            print("Quit without saving.")

    def _on_mouse(self, event: int, x_display: int, y_display: int, flags: int, _: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN and event != cv2.EVENT_RBUTTONDOWN:
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            self._mark_selected_missing()
            return

        x = min(max(x_display / self.scale, 0.0), float(self.width - 1))
        y = min(max(y_display / self.scale, 0.0), float(self.height - 1))

        if flags & cv2.EVENT_FLAG_CTRLKEY:
            self._select_nearest_keypoint(x, y)
            return

        visibility = 1 if flags & cv2.EVENT_FLAG_SHIFTKEY else 2
        self._set_selected_point(x, y, visibility)

    def _set_selected_point(self, x: float, y: float, visibility: int) -> None:
        point = self.people[self.selected_person][self.selected_keypoint]
        self.history.append((self.selected_person, self.selected_keypoint, point.copy()))
        self.people[self.selected_person][self.selected_keypoint] = [
            round(float(x), 2),
            round(float(y), 2),
            float(visibility),
        ]

    def _mark_selected_missing(self) -> None:
        self._set_selected_point(0.0, 0.0, 0)

    def _toggle_selected_visibility(self) -> None:
        point = self.people[self.selected_person][self.selected_keypoint]
        if not is_labeled(point):
            return
        new_visibility = 1 if int(point[2]) == 2 else 2
        self._set_selected_point(point[0], point[1], new_visibility)

    def _undo(self) -> None:
        if not self.history:
            return
        person_idx, keypoint_idx, old_point = self.history.pop()
        if person_idx >= len(self.people):
            return
        self.people[person_idx][keypoint_idx] = old_point
        self.selected_person = person_idx
        self.selected_keypoint = keypoint_idx

    def _select_nearest_keypoint(self, x: float, y: float) -> None:
        best: tuple[float, int, int] | None = None
        click = np.asarray([x, y], dtype=np.float32)
        for person_idx, person in enumerate(self.people):
            for keypoint_idx, point in enumerate(person):
                if not is_labeled(point):
                    continue
                dist = float(np.linalg.norm(click - np.asarray(point[:2], dtype=np.float32)))
                if best is None or dist < best[0]:
                    best = (dist, person_idx, keypoint_idx)

        if best is not None:
            _, self.selected_person, self.selected_keypoint = best

    def _select_next_keypoint(self) -> None:
        self.selected_keypoint = (self.selected_keypoint + 1) % len(COCO17_KEYPOINT_NAMES)

    def _select_prev_keypoint(self) -> None:
        self.selected_keypoint = (self.selected_keypoint - 1) % len(COCO17_KEYPOINT_NAMES)

    def _select_next_person(self) -> None:
        self.selected_person = (self.selected_person + 1) % len(self.people)

    def _select_prev_person(self) -> None:
        self.selected_person = (self.selected_person - 1) % len(self.people)

    def _add_person(self) -> None:
        self.people.append(empty_person())
        self.selected_person = len(self.people) - 1
        self.selected_keypoint = 0

    def _delete_selected_person(self) -> None:
        if len(self.people) <= 1:
            self.people = [empty_person()]
            self.selected_person = 0
            self.selected_keypoint = 0
            return
        self.people.pop(self.selected_person)
        self.selected_person = min(self.selected_person, len(self.people) - 1)
        self.selected_keypoint = min(self.selected_keypoint, len(COCO17_KEYPOINT_NAMES) - 1)

    def _render(self) -> np.ndarray:
        canvas = cv2.resize(
            self.image_bgr,
            (self.display_width, self.display_height),
            interpolation=cv2.INTER_AREA,
        )
        self._draw_people(canvas)
        self._draw_status(canvas)
        return canvas

    def _draw_people(self, canvas: np.ndarray) -> None:
        for person_idx, keypoints in enumerate(self.people):
            color = PERSON_COLORS_BGR[person_idx % len(PERSON_COLORS_BGR)]

            for src, dst in COCO17_SKELETON:
                if is_labeled(keypoints[src]) and is_labeled(keypoints[dst]):
                    cv2.line(
                        canvas,
                        self._display_point(keypoints[src]),
                        self._display_point(keypoints[dst]),
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            for keypoint_idx, point in enumerate(keypoints):
                if not is_labeled(point):
                    continue
                selected = person_idx == self.selected_person and keypoint_idx == self.selected_keypoint
                point_color = (255, 255, 255) if selected else color
                if int(point[2]) == 1:
                    point_color = (0, 255, 255)

                radius = 7 if selected else 4
                thickness = 2 if selected else -1
                cv2.circle(canvas, self._display_point(point), radius, point_color, thickness, cv2.LINE_AA)

                if self.show_labels:
                    label = f"{keypoint_idx}:{COCO17_KEYPOINT_NAMES[keypoint_idx]}"
                    cv2.putText(
                        canvas,
                        label,
                        self._display_point(point, x_offset=6, y_offset=-6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        point_color,
                        1,
                        cv2.LINE_AA,
                    )

    def _draw_status(self, canvas: np.ndarray) -> None:
        bar_height = 92
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_height), (0, 0, 0), -1)
        selected_name = COCO17_KEYPOINT_NAMES[self.selected_keypoint]
        selected_point = self.people[self.selected_person][self.selected_keypoint]
        selected_visibility = int(selected_point[2])
        lines = [
            (
                f"person {self.selected_person + 1}/{len(self.people)} | "
                f"keypoint {self.selected_keypoint}: {selected_name} | v={selected_visibility}"
            ),
            "left click=move selected, shift+left=move as occluded, ctrl+left=select nearest, right/m=missing",
            "[/]=prev/next keypoint, ,/.=prev/next person, a=add, d=delete person, v=toggle visibility",
            "s=save, f=save+exit, u=undo, l=labels on/off, q=quit",
        ]
        for idx, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (12, 20 + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def _display_point(
        self,
        point: list[float],
        *,
        x_offset: int = 0,
        y_offset: int = 0,
    ) -> tuple[int, int]:
        return (
            int(round(point[0] * self.scale)) + x_offset,
            int(round(point[1] * self.scale)) + y_offset,
        )

    def _save(self) -> None:
        filtered_people = [person for person in self.people if any(is_labeled(point) for point in person)]
        payload = {
            "filename": self.image_path.name,
            "image_path": str(self.image_path),
            "width": self.width,
            "height": self.height,
            "keypoint_set": "coco17",
            "people_count": len(filtered_people),
            "people": [
                self._person_payload(idx, keypoints)
                for idx, keypoints in enumerate(filtered_people, start=1)
            ],
            "annotation": {
                "source": "manual_coco17_annotator",
                "initial_json": str(self.input_json_path) if self.input_json_path else None,
                "initial_image_name": self.input_image_name or self.image_path.name,
                "initial_image_index": self.input_image_index,
                "keypoint_names": COCO17_KEYPOINT_NAMES,
                "visibility": {
                    "0": "not labeled",
                    "1": "labeled but not visible",
                    "2": "visible",
                },
            },
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(self.output_path)

    @staticmethod
    def _person_payload(person_id: int, keypoints: list[list[float]]) -> dict[str, Any]:
        coco_keypoints: list[float] = []
        keypoints_2d: list[list[float]] = []
        visibility: list[int] = []
        for x, y, v in keypoints:
            v_int = int(v)
            visibility.append(v_int)
            if v_int > 0:
                keypoints_2d.append([float(x), float(y)])
                coco_keypoints.extend([float(x), float(y), float(v_int)])
            else:
                keypoints_2d.append([0.0, 0.0])
                coco_keypoints.extend([0.0, 0.0, 0.0])

        return {
            "person_id": person_id,
            "keypoints_2d": keypoints_2d,
            "coco_keypoints": coco_keypoints,
            "visibility": visibility,
            "num_keypoints": sum(1 for item in visibility if item > 0),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Correct COCO17 keypoints manually, optionally starting from SAM3D JSON."
    )
    parser.add_argument("--image", required=True, help="Image path to annotate.")
    parser.add_argument("--output", required=True, help="Output JSON path.")
    parser.add_argument(
        "--input-json",
        default=None,
        help="Existing SAM3D/manual JSON to load before correction. Defaults to --output if it exists.",
    )
    parser.add_argument(
        "--image-name",
        default=None,
        help="Filename to select when --input-json is a multi-image results.json. Defaults to --image basename.",
    )
    parser.add_argument(
        "--input-image-index",
        type=int,
        default=None,
        help="Image index to select when --input-json is a multi-image results.json.",
    )
    parser.add_argument("--max-display-width", type=int, default=1200)
    parser.add_argument("--max-display-height", type=int, default=900)
    parser.add_argument("--hide-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotator = Coco17Annotator(
        image_path=Path(args.image),
        output_path=Path(args.output),
        input_json_path=Path(args.input_json) if args.input_json else None,
        input_image_name=args.image_name,
        input_image_index=args.input_image_index,
        max_display_width=args.max_display_width,
        max_display_height=args.max_display_height,
        show_labels=not args.hide_labels,
    )
    annotator.run()


if __name__ == "__main__":
    main()
