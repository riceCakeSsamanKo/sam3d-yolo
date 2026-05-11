from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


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
MEDIAPIPE33_SKELETON = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32),
]
SPEC_RESULT_KEYS = ("image_result", "image1_result", "image2_result")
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


def _valid_point(point: np.ndarray) -> bool:
    return bool(np.isfinite(point).all() and point[0] > 0 and point[1] > 0)


def _cv_point(point: np.ndarray) -> tuple[int, int]:
    return int(round(float(point[0]))), int(round(float(point[1])))


def _skeleton_for_format(keypoint_format: str, keypoint_count: int) -> list[tuple[int, int]]:
    if keypoint_format == "mediapipe33" or keypoint_count == 33:
        return MEDIAPIPE33_SKELETON
    if keypoint_format == "coco17" or keypoint_count == 17:
        return COCO17_SKELETON
    return []


def _spec_person_to_overlay_person(
    person_payload: dict[str, Any],
    *,
    keypoint_format: str,
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    keypoints = []
    names = []
    for item in person_payload.get("keypoints", []):
        x_norm = float(item.get("x", 0.0) or 0.0)
        y_norm = float(item.get("y", 0.0) or 0.0)
        visible = bool(item.get("visible", False))
        confidence = float(item.get("confidence", 0.0) or 0.0)
        if visible and confidence > 0:
            keypoints.append([x_norm * image_width, y_norm * image_height])
        else:
            keypoints.append([0.0, 0.0])
        names.append(str(item.get("name", item.get("id", len(names)))))

    person = {
        "person_id": person_payload.get("person_id", 1),
        "keypoint_format": keypoint_format,
        "keypoint_names": names,
        "keypoints_2d": keypoints,
    }

    bbox = person_payload.get("bbox")
    if isinstance(bbox, dict):
        person["bbox_xyxy"] = [
            float(bbox.get("x1", 0.0) or 0.0) * image_width,
            float(bbox.get("y1", 0.0) or 0.0) * image_height,
            float(bbox.get("x2", 0.0) or 0.0) * image_width,
            float(bbox.get("y2", 0.0) or 0.0) * image_height,
        ]
    return person


def _spec_result_to_people(
    result: dict[str, Any],
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    keypoint_format = str(result.get("keypoint_format", ""))
    persons = result.get("persons")
    if isinstance(persons, list):
        return [
            _spec_person_to_overlay_person(
                person,
                keypoint_format=keypoint_format,
                image_width=image_width,
                image_height=image_height,
            )
            for person in persons
            if isinstance(person, dict)
        ]

    if isinstance(result.get("keypoints"), list):
        legacy_person = {
            "person_id": result.get("selected_person_id", 1),
            "keypoints": result.get("keypoints", []),
            "bbox": result.get("bbox"),
        }
        return [
            _spec_person_to_overlay_person(
                legacy_person,
                keypoint_format=keypoint_format,
                image_width=image_width,
                image_height=image_height,
            )
        ]

    return []


def _extract_people(
    payload: dict[str, Any],
    image_index: int,
    image_width: int,
    image_height: int,
    result_key: str,
) -> list[dict[str, Any]]:
    if isinstance(payload.get("keypoints"), list):
        return _spec_result_to_people(payload, image_width, image_height)

    if result_key != "auto":
        result = payload.get(result_key)
        if isinstance(result, dict):
            return _spec_result_to_people(result, image_width, image_height)
        raise ValueError(f"Could not find result object at JSON key: {result_key}")

    for key in SPEC_RESULT_KEYS:
        result = payload.get(key)
        if isinstance(result, dict):
            return _spec_result_to_people(result, image_width, image_height)

    if isinstance(payload.get("people"), list):
        return payload["people"]

    images = payload.get("images")
    if isinstance(images, list):
        if image_index < 0 or image_index >= len(images):
            raise ValueError(f"image_index {image_index} is out of range for {len(images)} images")
        people = images[image_index].get("people")
        if isinstance(people, list):
            return people

    raise ValueError(
        "Could not find keypoints in JSON payload. Expected image_result, "
        "image1_result, image2_result, people, or images[].people."
    )


def draw_keypoints_overlay(
    image_bgr: np.ndarray,
    people: list[dict[str, Any]],
    *,
    draw_skeleton: bool = True,
    point_radius: int = 3,
    line_thickness: int = 2,
) -> np.ndarray:
    overlay = image_bgr.copy()

    for person_index, person in enumerate(people):
        keypoints = np.asarray(person.get("keypoints_2d", []), dtype=np.float32)
        if keypoints.ndim != 2 or keypoints.shape[1] < 2:
            continue
        keypoints = keypoints[:, :2]
        color = PERSON_COLORS_BGR[person_index % len(PERSON_COLORS_BGR)]
        keypoint_format = str(person.get("keypoint_format", ""))
        skeleton = _skeleton_for_format(keypoint_format, len(keypoints))

        bbox = person.get("bbox_xyxy")
        if isinstance(bbox, list) and len(bbox) >= 4:
            x1, y1, x2, y2 = np.asarray(bbox[:4], dtype=np.float32).astype(int).tolist()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, max(line_thickness, 1))

        if draw_skeleton and skeleton:
            for src, dst in skeleton:
                if _valid_point(keypoints[src]) and _valid_point(keypoints[dst]):
                    cv2.line(
                        overlay,
                        _cv_point(keypoints[src]),
                        _cv_point(keypoints[dst]),
                        color,
                        line_thickness,
                        cv2.LINE_AA,
                    )

        for point in keypoints:
            if _valid_point(point):
                cv2.circle(
                    overlay,
                    _cv_point(point),
                    point_radius,
                    color,
                    -1,
                    cv2.LINE_AA,
                )

    return overlay


def draw_response_overlay(
    image_bgr: np.ndarray,
    response_json: dict[str, Any],
    *,
    result_key: str = "auto",
    image_index: int = 0,
    draw_skeleton: bool = True,
    point_radius: int = 3,
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw a /v1/infer/image response JSON on top of the original image."""
    image_height, image_width = image_bgr.shape[:2]
    people = _extract_people(
        response_json,
        image_index,
        image_width,
        image_height,
        result_key,
    )
    return draw_keypoints_overlay(
        image_bgr,
        people,
        draw_skeleton=draw_skeleton,
        point_radius=point_radius,
        line_thickness=line_thickness,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw SAM3D keypoint JSON from /v1/infer/image on the original image."
    )
    parser.add_argument("--image", required=True, help="Original image path.")
    parser.add_argument("--keypoints-json", required=True, help="JSON response or results.json path.")
    parser.add_argument("--output", required=True, help="Output overlay image path.")
    parser.add_argument(
        "--image-index",
        type=int,
        default=0,
        help="Image index when reading a multi-image results.json payload.",
    )
    parser.add_argument(
        "--result-key",
        default="auto",
        help="For /v1/infer/image JSON, choose auto, image_result, image1_result, or image2_result.",
    )
    parser.add_argument("--no-skeleton", action="store_true", help="Draw points only.")
    parser.add_argument("--point-radius", type=int, default=3)
    parser.add_argument("--line-thickness", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    json_path = Path(args.keypoints_json)
    output_path = Path(args.output)

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    payload = json.loads(json_path.read_text())
    overlay = draw_response_overlay(
        image_bgr,
        payload,
        result_key=args.result_key,
        image_index=args.image_index,
        draw_skeleton=not args.no_skeleton,
        point_radius=args.point_radius,
        line_thickness=args.line_thickness,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise RuntimeError(f"Failed to write overlay image: {output_path}")
    print(output_path)


if __name__ == "__main__":
    main()
