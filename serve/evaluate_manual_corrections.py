#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


DATASET_ROOT = Path(
    "/home/mulsoap0504/성모 평가 데이터셋/images/아나파 연구원 어깨 사진 데이터"
)
DEFAULT_RESULT_FOLDER_NAME = "yolo-x + sam3d-body-vith"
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
COCO17_OKS_SIGMAS = [
    0.026,
    0.025,
    0.025,
    0.035,
    0.035,
    0.079,
    0.079,
    0.072,
    0.072,
    0.062,
    0.062,
    0.107,
    0.107,
    0.087,
    0.087,
    0.089,
    0.089,
]
OKS_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def finite_xy(point: Any) -> tuple[float, float] | None:
    if not isinstance(point, list | tuple) or len(point) < 2:
        return None
    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def keypoints_from_person(person: dict[str, Any]) -> list[tuple[float, float] | None]:
    points = person.get("keypoints_2d")
    if isinstance(points, list):
        return [finite_xy(point) for point in points[:17]] + [None] * max(0, 17 - len(points))

    coco = person.get("coco_keypoints")
    if isinstance(coco, list):
        parsed = []
        for idx in range(17):
            base = idx * 3
            parsed.append(finite_xy(coco[base : base + 2]))
        return parsed

    return [None] * 17


def visibility_from_person(person: dict[str, Any]) -> list[int]:
    visibility = person.get("visibility")
    if isinstance(visibility, list):
        return [int(v) if isinstance(v, int | float) else 0 for v in visibility[:17]] + [0] * max(
            0, 17 - len(visibility)
        )

    coco = person.get("coco_keypoints")
    if isinstance(coco, list):
        parsed = []
        for idx in range(17):
            base = idx * 3
            try:
                parsed.append(int(float(coco[base + 2])))
            except (IndexError, TypeError, ValueError):
                parsed.append(0)
        return parsed

    return [2 if point is not None else 0 for point in keypoints_from_person(person)]


def image_lookup(results_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    images = results_payload.get("images", [])
    if not isinstance(images, list):
        return {}
    return {str(image.get("filename")): image for image in images if image.get("filename")}


def bbox_area_xyxy(bbox: Any) -> float | None:
    if not isinstance(bbox, list | tuple) or len(bbox) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in bbox[:4])
    except (TypeError, ValueError):
        return None
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    area = width * height
    return area if area > 0 else None


def visible_keypoint_bbox_area(
    points: list[tuple[float, float] | None],
    visibility: list[int],
) -> float | None:
    visible_points = [point for point, visible in zip(points, visibility) if visible > 0 and point is not None]
    if not visible_points:
        return None
    xs = [point[0] for point in visible_points]
    ys = [point[1] for point in visible_points]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    area = width * height
    return area if area > 0 else None


def person_oks(
    *,
    gt_points: list[tuple[float, float] | None],
    gt_visibility: list[int],
    pred_points: list[tuple[float, float] | None],
    area: float,
) -> tuple[float | None, int, int]:
    scores = []
    matched = 0
    for idx, (gt_point, pred_point, visible) in enumerate(zip(gt_points, pred_points, gt_visibility)):
        if visible <= 0 or gt_point is None:
            continue
        if pred_point is None:
            scores.append(0.0)
            continue
        distance_sq = (gt_point[0] - pred_point[0]) ** 2 + (gt_point[1] - pred_point[1]) ** 2
        variance = (COCO17_OKS_SIGMAS[idx] * 2) ** 2
        scores.append(math.exp(-(distance_sq / max(area, 1.0)) / variance / 2))
        matched += 1
    return (mean(scores), len(scores), matched)


def match_person(gt_person: dict[str, Any], pred_people: list[dict[str, Any]], fallback_index: int) -> dict[str, Any] | None:
    gt_id = gt_person.get("person_id")
    if gt_id is not None:
        for pred_person in pred_people:
            if pred_person.get("person_id") == gt_id:
                return pred_person
    if fallback_index < len(pred_people):
        return pred_people[fallback_index]
    return None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def rounded(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def path_labels(result_dir: Path) -> dict[str, str]:
    return {
        "researcher": result_dir.parent.parent.parent.name,
        "view": result_dir.parent.parent.name,
        "distance": result_dir.parent.name,
    }


def evaluate_file(correction_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    result_dir = correction_path.parent.parent
    results_json = result_dir / "results.json"
    correction = load_json(correction_path)
    filename = str(correction.get("filename") or f"{correction_path.stem}.jpg")
    labels = path_labels(result_dir)

    if not results_json.exists():
        return [], {
            "filename": filename,
            "correction_path": str(correction_path),
            "error": f"missing results.json: {results_json}",
        }, []

    result_image = image_lookup(load_json(results_json)).get(filename)
    if result_image is None:
        return [], {
            "filename": filename,
            "correction_path": str(correction_path),
            "results_json": str(results_json),
            "error": "filename not found in results.json",
        }, []

    width = int(correction.get("width") or result_image.get("width") or 0)
    height = int(correction.get("height") or result_image.get("height") or 0)
    norm_threshold = max(1.0, min(width, height) * 0.05)
    pred_people = result_image.get("people") if isinstance(result_image.get("people"), list) else []
    gt_people = correction.get("people") if isinstance(correction.get("people"), list) else []
    rows: list[dict[str, Any]] = []
    person_rows: list[dict[str, Any]] = []
    distances: list[float] = []
    oks_scores: list[float] = []

    for person_index, gt_person in enumerate(gt_people):
        pred_person = match_person(gt_person, pred_people, person_index)
        gt_points = keypoints_from_person(gt_person)
        gt_visibility = visibility_from_person(gt_person)
        pred_points = keypoints_from_person(pred_person) if pred_person else [None] * 17
        gt_area = visible_keypoint_bbox_area(gt_points, gt_visibility)
        pred_area = bbox_area_xyxy(pred_person.get("bbox_xyxy")) if pred_person else None
        oks_area = max(value for value in [gt_area, pred_area, 1.0] if value is not None)
        oks, visible_person_keypoints, matched_person_keypoints = person_oks(
            gt_points=gt_points,
            gt_visibility=gt_visibility,
            pred_points=pred_points,
            area=oks_area,
        )
        if oks is not None:
            oks_scores.append(oks)
        person_rows.append(
            {
                **labels,
                "filename": filename,
                "image_path": correction.get("image_path") or "",
                "result_dir": str(result_dir),
                "person_index": person_index,
                "person_id": gt_person.get("person_id", ""),
                "visible_gt_keypoints": visible_person_keypoints,
                "matched_keypoints": matched_person_keypoints,
                "oks_area_px2": oks_area,
                "oks": oks,
                **{f"oks_ge_{int(threshold * 100)}": bool(oks is not None and oks >= threshold) for threshold in OKS_THRESHOLDS},
            }
        )

        for keypoint_index, name in enumerate(COCO17_KEYPOINT_NAMES):
            gt_point = gt_points[keypoint_index]
            pred_point = pred_points[keypoint_index]
            gt_visible = gt_visibility[keypoint_index] > 0
            distance = None
            ok_5px = ok_10px = ok_20px = ok_norm = False

            if gt_visible and gt_point is not None and pred_point is not None:
                distance = math.dist(gt_point, pred_point)
                distances.append(distance)
                ok_5px = distance <= 5
                ok_10px = distance <= 10
                ok_20px = distance <= 20
                ok_norm = distance <= norm_threshold

            rows.append(
                {
                    **labels,
                    "filename": filename,
                    "image_path": correction.get("image_path") or "",
                    "result_dir": str(result_dir),
                    "results_json": str(results_json),
                    "correction_path": str(correction_path),
                    "width": width,
                    "height": height,
                    "person_index": person_index,
                    "person_id": gt_person.get("person_id", ""),
                    "keypoint_index": keypoint_index,
                    "keypoint_name": name,
                    "gt_visible": gt_visible,
                    "gt_x": gt_point[0] if gt_point else "",
                    "gt_y": gt_point[1] if gt_point else "",
                    "pred_x": pred_point[0] if pred_point else "",
                    "pred_y": pred_point[1] if pred_point else "",
                    "distance_px": distance,
                    "ok_5px": ok_5px,
                    "ok_10px": ok_10px,
                    "ok_20px": ok_20px,
                    "ok_5pct_min_side": ok_norm,
                }
            )

    image_summary = {
        **labels,
        "filename": filename,
        "image_path": correction.get("image_path") or "",
        "result_dir": str(result_dir),
        "correction_path": str(correction_path),
        "results_json": str(results_json),
        "width": width,
        "height": height,
        "gt_people": len(gt_people),
        "pred_people": len(pred_people),
        "matched_keypoints": len(distances),
        "mean_error_px": mean(distances),
        "max_error_px": max(distances) if distances else None,
        "norm_threshold_px": norm_threshold,
        "mean_oks": mean(oks_scores),
    }
    return rows, image_summary, person_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(
    rows: list[dict[str, Any]],
    image_summaries: list[dict[str, Any]],
    person_rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    matched = [row for row in rows if row["gt_visible"] and row["distance_px"] is not None]
    visible_gt = [row for row in rows if row["gt_visible"]]
    distances = [float(row["distance_px"]) for row in matched]

    def rate(field: str) -> float | None:
        if not visible_gt:
            return None
        return sum(1 for row in visible_gt if row[field]) / len(visible_gt)

    oks_scores = [float(row["oks"]) for row in person_rows if row["oks"] is not None]
    oks_ap_values = [
        sum(1 for row in person_rows if row["oks"] is not None and row[f"oks_ge_{int(threshold * 100)}"]) / len(person_rows)
        for threshold in OKS_THRESHOLDS
    ] if person_rows else []

    return {
        "images_with_manual_corrections": len(image_summaries),
        "person_instances": len(person_rows),
        "files_with_errors": len(errors),
        "visible_gt_keypoints": len(visible_gt),
        "matched_keypoints": len(matched),
        "missing_pred_keypoints": len(visible_gt) - len(matched),
        "mean_error_px": rounded(mean(distances)),
        "median_error_px": rounded(sorted(distances)[len(distances) // 2] if distances else None),
        "max_error_px": rounded(max(distances) if distances else None),
        "pck_5px": rounded(rate("ok_5px")),
        "pck_10px": rounded(rate("ok_10px")),
        "pck_20px": rounded(rate("ok_20px")),
        "pck_5pct_min_side": rounded(rate("ok_5pct_min_side")),
        "mean_oks": rounded(mean(oks_scores)),
        "oks_ap_50": rounded(oks_ap_values[0] if oks_ap_values else None),
        "oks_ap_75": rounded(oks_ap_values[5] if oks_ap_values else None),
        "oks_ap_50_95": rounded(mean(oks_ap_values)),
    }


def per_keypoint(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["keypoint_name"])].append(row)

    output = []
    for name in COCO17_KEYPOINT_NAMES:
        group = grouped[name]
        visible = [row for row in group if row["gt_visible"]]
        matched = [row for row in visible if row["distance_px"] is not None]
        distances = [float(row["distance_px"]) for row in matched]
        denom = len(visible) or 1
        output.append(
            {
                "keypoint_name": name,
                "visible_gt": len(visible),
                "matched": len(matched),
                "missing_pred": len(visible) - len(matched),
                "mean_error_px": rounded(mean(distances)),
                "max_error_px": rounded(max(distances) if distances else None),
                "pck_10px": rounded(sum(1 for row in visible if row["ok_10px"]) / denom),
                "pck_20px": rounded(sum(1 for row in visible if row["ok_20px"]) / denom),
                "pck_5pct_min_side": rounded(sum(1 for row in visible if row["ok_5pct_min_side"]) / denom),
            }
        )
    return output


def grouped_summary(rows: list[dict[str, Any]], person_rows: list[dict[str, Any]], group_field: str) -> list[dict[str, Any]]:
    groups = sorted({str(row[group_field]) for row in rows})
    output = []
    for group in groups:
        group_rows = [row for row in rows if str(row[group_field]) == group]
        group_person_rows = [row for row in person_rows if str(row[group_field]) == group]
        group_summary = aggregate(group_rows, [], group_person_rows, [])
        output.append(
            {
                group_field: group,
                "person_instances": group_summary["person_instances"],
                "visible_gt_keypoints": group_summary["visible_gt_keypoints"],
                "matched_keypoints": group_summary["matched_keypoints"],
                "mean_error_px": group_summary["mean_error_px"],
                "pck_10px": group_summary["pck_10px"],
                "pck_20px": group_summary["pck_20px"],
                "pck_5pct_min_side": group_summary["pck_5pct_min_side"],
                "mean_oks": group_summary["mean_oks"],
                "oks_ap_50": group_summary["oks_ap_50"],
                "oks_ap_75": group_summary["oks_ap_75"],
                "oks_ap_50_95": group_summary["oks_ap_50_95"],
            }
        )
    return output


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            values.append("" if value is None else str(value))
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *body])


def write_notion_summary(
    path: Path,
    summary: dict[str, Any],
    keypoint_summary: list[dict[str, Any]],
    researcher_summary: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    top_keypoints = sorted(
        keypoint_summary,
        key=lambda row: -1 if row["mean_error_px"] is None else float(row["mean_error_px"]),
        reverse=True,
    )
    content = f"""# 아나파 연구원 어깨 사진 데이터 키포인트 성능평가

## 평가 기준

- 평가 대상: 모든 연구원의 `manual_corrections`가 있는 이미지
- 정답 기준: 사람이 보정한 `manual_corrections/*.json`
- 예측 기준: 각 결과 폴더의 원본 `results.json`
- PCK: 정답 좌표와 예측 좌표의 픽셀 거리 기준 정확도
- OKS: COCO 방식의 Object Keypoint Similarity. GT bbox가 따로 없어서 수동 키포인트 bbox와 예측 bbox 중 더 큰 면적을 사람 scale로 사용

## 전체 요약

{markdown_table([summary], list(summary.keys()))}

## 연구원별 요약

{markdown_table(researcher_summary, list(researcher_summary[0].keys()) if researcher_summary else [])}

## 키포인트별 요약

{markdown_table(top_keypoints, list(top_keypoints[0].keys()) if top_keypoints else [])}
"""
    path.write_text(content, encoding="utf-8")


def person_points(rows: list[dict[str, Any]], filename: str, person_index: int, prefix: str) -> list[tuple[int, float, float]]:
    points = []
    for row in rows:
        if row["filename"] != filename or row["person_index"] != person_index:
            continue
        x = row[f"{prefix}_x"]
        y = row[f"{prefix}_y"]
        if isinstance(x, int | float) and isinstance(y, int | float):
            points.append((int(row["keypoint_index"]), float(x), float(y)))
    return points


def svg_overlay(rows: list[dict[str, Any]], image: dict[str, Any]) -> str:
    filename = str(image["filename"])
    width = int(image["width"])
    height = int(image["height"])
    people = sorted({int(row["person_index"]) for row in rows if row["filename"] == filename})
    parts = [f'<svg class="overlay" viewBox="0 0 {width} {height}" aria-hidden="true">']
    for person_index in people:
        for prefix, color in (("pred", "#ff4d4d"), ("gt", "#2ecc71")):
            points = dict((idx, (x, y)) for idx, x, y in person_points(rows, filename, person_index, prefix))
            for a, b in COCO17_SKELETON:
                if a in points and b in points:
                    ax, ay = points[a]
                    bx, by = points[b]
                    parts.append(
                        f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{bx:.2f}" y2="{by:.2f}" stroke="{color}" stroke-width="3" opacity="0.65" />'
                    )
            for idx, (x, y) in points.items():
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"><title>{html.escape(COCO17_KEYPOINT_NAMES[idx])}</title></circle>'
                )
    parts.append("</svg>")
    return "\n".join(parts)


def write_html_report(path: Path, rows: list[dict[str, Any]], image_summaries: list[dict[str, Any]], summary: dict[str, Any], limit: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sorted(
        image_summaries,
        key=lambda item: (-1 if item.get("mean_error_px") is None else float(item["mean_error_px"])),
        reverse=True,
    )
    if limit > 0:
        ranked = ranked[:limit]

    cards = []
    for image in ranked:
        image_path = Path(str(image.get("image_path") or ""))
        image_uri = image_path.as_uri() if image_path.exists() else ""
        filename = html.escape(str(image["filename"]))
        mean_error = image.get("mean_error_px")
        max_error = image.get("max_error_px")
        cards.append(
            f"""
<section class="image-card">
  <div class="image-meta">
    <strong>{filename}</strong>
    <span>mean {mean_error:.2f}px</span>
    <span>max {max_error:.2f}px</span>
    <span>{html.escape(str(image.get("result_dir", "")))}</span>
  </div>
  <div class="stage" style="aspect-ratio: {int(image["width"])} / {int(image["height"])}">
    <img src="{html.escape(image_uri)}" alt="{filename}">
    {svg_overlay(rows, image)}
  </div>
</section>
"""
        )

    metric_items = "\n".join(
        f"<dt>{html.escape(str(key))}</dt><dd>{html.escape(str(value))}</dd>" for key, value in summary.items()
    )
    document = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Keypoint Evaluation Report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; color: #202124; background: #f6f7f9; }}
    h1 {{ font-size: 24px; margin: 0 0 16px; }}
    dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 8px 16px; max-width: 760px; }}
    dt {{ font-weight: 700; }}
    dd {{ margin: 0; }}
    .legend {{ display: flex; gap: 16px; margin: 16px 0 24px; }}
    .legend span::before {{ content: ""; display: inline-block; width: 12px; height: 12px; margin-right: 6px; vertical-align: -1px; border-radius: 50%; }}
    .gt::before {{ background: #2ecc71; }}
    .pred::before {{ background: #ff4d4d; }}
    .image-card {{ margin: 0 0 28px; background: white; border: 1px solid #dde1e6; border-radius: 8px; overflow: hidden; }}
    .image-meta {{ display: flex; flex-wrap: wrap; gap: 12px; padding: 12px 14px; font-size: 13px; border-bottom: 1px solid #dde1e6; }}
    .stage {{ position: relative; width: min(100%, 900px); margin: 0 auto; background: #111; }}
    .stage img, .overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }}
  </style>
</head>
<body>
  <h1>Keypoint Evaluation Report</h1>
  <dl>{metric_items}</dl>
  <div class="legend"><span class="gt">manual correction</span><span class="pred">results.json prediction</span></div>
  {''.join(cards)}
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SAM3D COCO17 results against manual_corrections sidecar JSON files."
    )
    parser.add_argument("--parent-dir", default=str(DATASET_ROOT))
    parser.add_argument("--result-folder-name", default=DEFAULT_RESULT_FOLDER_NAME)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to parent-dir/keypoint_evaluation/<result-folder-name>.",
    )
    parser.add_argument("--html-limit", type=int, default=80, help="Worst images to include in report.html. Use 0 to skip.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parent_dir = Path(args.parent_dir)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else parent_dir / "keypoint_evaluation" / args.result_folder_name.replace(" ", "_").replace("+", "plus")
    )
    correction_paths = sorted(parent_dir.rglob(f"{args.result_folder_name}/manual_corrections/*.json"))

    rows: list[dict[str, Any]] = []
    image_summaries: list[dict[str, Any]] = []
    person_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for correction_path in correction_paths:
        file_rows, image_summary, file_person_rows = evaluate_file(correction_path)
        if image_summary.get("error"):
            errors.append(image_summary)
            continue
        rows.extend(file_rows)
        image_summaries.append(image_summary)
        person_rows.extend(file_person_rows)

    summary = aggregate(rows, image_summaries, person_rows, errors)
    keypoint_summary = per_keypoint(rows)
    researcher_summary = grouped_summary(rows, person_rows, "researcher")
    view_summary = grouped_summary(rows, person_rows, "view")
    distance_summary = grouped_summary(rows, person_rows, "distance")
    write_json(
        output_dir / "summary.json",
        {
            "summary": summary,
            "evaluation_notes": {
                "gt_source": "manual_corrections/*.json",
                "prediction_source": "results.json",
                "pck_definition": "Euclidean distance between predicted and manual keypoint coordinates.",
                "oks_definition": "COCO-style OKS using the larger of manual-keypoint bbox area and predicted bbox area as the person scale.",
                "oks_thresholds": OKS_THRESHOLDS,
            },
            "errors": errors,
        },
    )
    write_csv(output_dir / "per_keypoint.csv", keypoint_summary, list(keypoint_summary[0].keys()) if keypoint_summary else [])
    write_csv(output_dir / "per_keypoint_detail.csv", rows, list(rows[0].keys()) if rows else [])
    write_csv(output_dir / "per_image.csv", image_summaries, list(image_summaries[0].keys()) if image_summaries else [])
    write_csv(output_dir / "per_person_oks.csv", person_rows, list(person_rows[0].keys()) if person_rows else [])
    write_csv(output_dir / "per_researcher.csv", researcher_summary, list(researcher_summary[0].keys()) if researcher_summary else [])
    write_csv(output_dir / "per_view.csv", view_summary, list(view_summary[0].keys()) if view_summary else [])
    write_csv(output_dir / "per_distance.csv", distance_summary, list(distance_summary[0].keys()) if distance_summary else [])
    write_notion_summary(output_dir / "notion_summary.md", summary, keypoint_summary, researcher_summary)
    if args.html_limit != 0:
        write_html_report(output_dir / "report.html", rows, image_summaries, summary, args.html_limit)

    print(f"Manual corrections: {len(correction_paths)}")
    print(f"Evaluated images:    {len(image_summaries)}")
    print(f"Matched keypoints:   {summary['matched_keypoints']} / {summary['visible_gt_keypoints']}")
    print(f"Mean error:          {summary['mean_error_px']} px")
    print(f"PCK@10px:            {summary['pck_10px']}")
    print(f"PCK@20px:            {summary['pck_20px']}")
    print(f"PCK@5% min side:     {summary['pck_5pct_min_side']}")
    print(f"Mean OKS:            {summary['mean_oks']}")
    print(f"OKS AP@0.50:         {summary['oks_ap_50']}")
    print(f"OKS AP@0.75:         {summary['oks_ap_75']}")
    print(f"OKS AP@[.50:.95]:    {summary['oks_ap_50_95']}")
    print(f"Output:              {output_dir}")


if __name__ == "__main__":
    main()
