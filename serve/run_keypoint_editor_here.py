#!/usr/bin/env python3
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
from pathlib import Path


DATASET_ROOT = Path(
    "/home/mulsoap0504/성모 평가 데이터셋/images/아나파 연구원 어깨 사진 데이터"
)
DEFAULT_PERSON = "가산"
DEFAULT_VIEW = "정면"
DEFAULT_DISTANCE = "근처"
DEFAULT_DETECTOR = "x"
DEFAULT_IMAGE_NAME = None


def find_available_port(preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", preferred_port)) != 0:
            return preferred_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the browser keypoint editor here.")
    parser.add_argument(
        "--parent-dir",
        default=str(DATASET_ROOT),
        help="Parent folder. Defaults to the shoulder dataset root and loads every yolo-x result folder.",
    )
    parser.add_argument(
        "--single-folder",
        action="store_true",
        help="Open only one person/view/distance result folder instead of every descendant result folder.",
    )
    parser.add_argument("--person", default=DEFAULT_PERSON)
    parser.add_argument("--view", default=DEFAULT_VIEW, choices=["정면", "측면"])
    parser.add_argument("--distance", default=DEFAULT_DISTANCE, choices=["근처", "멀리"])
    parser.add_argument("--detector", default=DEFAULT_DETECTOR, choices=["x", "m"])
    parser.add_argument("--image-name", default=DEFAULT_IMAGE_NAME)
    parser.add_argument("--image-index", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="Review every image in this result folder.")
    parser.add_argument(
        "--update-results-json",
        action="store_true",
        help="Also write corrections back into results.json after creating results.json.bak.",
    )
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parent_dir = Path(args.parent_dir)
    result_folder_name = f"yolo-{args.detector} + sam3d-body-vith"
    result_dir = parent_dir / args.person / args.view / args.distance / result_folder_name
    editor_path = Path(__file__).resolve().parent / "windows_existing_results_editor.py"
    port = find_available_port(args.port)

    command = [sys.executable, str(editor_path), "--port", str(port)]
    if args.single_folder:
        if not result_dir.exists():
            raise FileNotFoundError(result_dir)
        if not (result_dir / "results.json").exists():
            raise FileNotFoundError(result_dir / "results.json")
        command.extend(["--result-dir", str(result_dir)])
    else:
        if not parent_dir.exists():
            raise FileNotFoundError(parent_dir)
        command.extend(
            [
                "--parent-dir",
                str(parent_dir),
                "--result-folder-name",
                result_folder_name,
            ]
        )

    if args.all:
        command.append("--all")
    elif args.image_index is not None:
        command.extend(["--image-index", str(args.image_index)])
    elif args.image_name:
        command.extend(["--image-name", args.image_name])

    if args.update_results_json:
        command.append("--update-results-json")

    print("Starting keypoint editor with:")
    if args.single_folder:
        print(f"  result_dir: {result_dir}")
    else:
        print(f"  parent_dir: {parent_dir}")
        print(f"  baseline:   {result_folder_name}")
    print(f"  browser:    http://127.0.0.1:{port}")
    print("")
    print("Controls:")
    print("  Ctrl+click: select nearest keypoint")
    print("  click: move selected keypoint")
    print("  right click or m: mark missing")
    print("  s: save")
    print("")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
