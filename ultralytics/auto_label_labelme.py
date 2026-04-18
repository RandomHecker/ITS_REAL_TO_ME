#!/usr/bin/env python3
"""
Use a trained YOLO model to auto-label unlabeled images in LabelMe JSON format.

Features
- Scans a folder recursively or non-recursively for images.
- Skips images that already have a same-name .json file in the same directory.
- Runs YOLO detection and converts boxes to LabelMe rectangle annotations.
- Optionally embeds imageData (base64) for direct LabelMe compatibility.
- Supports confidence / IoU thresholds and dry-run mode.

Example:
python auto_label_labelme.py \
  --model /home/hsuanhao/ultralytics/runs/detect/train2/weights/best.pt \
  --input /home/hsuanhao/dataset/reducer/reducer \
  --conf 0.25 --iou 0.45 --embed-image-data
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Detection:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-label unlabeled images into LabelMe JSON using YOLO.")
    parser.add_argument("--model", type=str, required=True, help="Path to YOLO .pt model")
    parser.add_argument("--input", type=str, required=True, help="Folder containing images (and maybe existing json files)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", type=str, default=None, help="cuda:0, cpu, etc. Default: auto")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per image")
    parser.add_argument("--embed-image-data", action="store_true", help="Embed imageData base64 into LabelMe JSON")
    parser.add_argument("--recursive", action="store_true", help="Scan subfolders recursively")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing json files")
    parser.add_argument("--save-empty", action="store_true", help="Save empty LabelMe json even when no objects are detected")
    parser.add_argument("--dry-run", action="store_true", help="Do inference without writing files")
    return parser.parse_args()


def find_images(root: Path, recursive: bool) -> List[Path]:
    iterator: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    images = [p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(images)


def get_unlabeled_images(images: List[Path], overwrite: bool) -> Tuple[List[Path], List[Path]]:
    unlabeled: List[Path] = []
    skipped: List[Path] = []
    for img_path in images:
        json_path = img_path.with_suffix(".json")
        if json_path.exists() and not overwrite:
            skipped.append(img_path)
        else:
            unlabeled.append(img_path)
    return unlabeled, skipped


def image_to_base64(image_path: Path) -> str:
    data = image_path.read_bytes()
    return base64.b64encode(data).decode("utf-8")


def build_labelme_json(
    image_path: Path,
    image_width: int,
    image_height: int,
    detections: List[Detection],
    embed_image_data: bool,
) -> dict:
    shapes = []
    for det in detections:
        shape = {
            "label": det.label,
            "points": [[float(det.x1), float(det.y1)], [float(det.x2), float(det.y2)]],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {},
            "mask": None,
        }
        shapes.append(shape)

    return {
        "version": "5.8.2",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path.name,
        "imageData": image_to_base64(image_path) if embed_image_data else None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
    }


def main() -> int:
    args = parse_args()

    input_dir = Path(args.input)
    model_path = Path(args.model)

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"[ERROR] Input folder does not exist or is not a folder: {input_dir}", file=sys.stderr)
        return 1
    if not model_path.exists():
        print(f"[ERROR] Model file does not exist: {model_path}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
        from PIL import Image
    except ImportError as exc:
        print("[ERROR] Missing dependencies. Please install: pip install ultralytics pillow", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 1

    images = find_images(input_dir, args.recursive)
    unlabeled, skipped = get_unlabeled_images(images, overwrite=args.overwrite)

    print(f"[INFO] Total images found: {len(images)}")
    print(f"[INFO] Images already labeled (skipped): {len(skipped)}")
    print(f"[INFO] Images to auto-label: {len(unlabeled)}")

    if not unlabeled:
        print("[INFO] Nothing to do.")
        return 0

    model = YOLO(str(model_path))
    names = model.names

    written = 0
    empty_count = 0
    failed = 0

    for idx, img_path in enumerate(unlabeled, start=1):
        json_path = img_path.with_suffix(".json")
        try:
            with Image.open(img_path) as img:
                width, height = img.size

            results = model.predict(
                source=str(img_path),
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
                max_det=args.max_det,
                verbose=False,
            )

            result = results[0]
            detections: List[Detection] = []

            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().numpy()
                cls = result.boxes.cls.cpu().numpy().astype(int)
                confs = result.boxes.conf.cpu().numpy()

                for box, cls_id, conf in zip(xyxy, cls, confs):
                    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                    label = str(names[int(cls_id)])
                    detections.append(Detection(label=label, x1=x1, y1=y1, x2=x2, y2=y2, conf=float(conf)))

            if not detections and not args.save_empty:
                empty_count += 1
                print(f"[{idx}/{len(unlabeled)}] No detections, skipped: {img_path.name}")
                continue

            labelme_obj = build_labelme_json(
                image_path=img_path,
                image_width=width,
                image_height=height,
                detections=detections,
                embed_image_data=args.embed_image_data,
            )

            if args.dry_run:
                print(f"[{idx}/{len(unlabeled)}] DRY RUN -> would write: {json_path.name} ({len(detections)} objects)")
                continue

            with json_path.open("w", encoding="utf-8") as f:
                json.dump(labelme_obj, f, ensure_ascii=False, indent=2)

            written += 1
            print(f"[{idx}/{len(unlabeled)}] Wrote {json_path.name} ({len(detections)} objects)")

        except Exception as exc:
            failed += 1
            print(f"[{idx}/{len(unlabeled)}] [ERROR] {img_path.name}: {exc}", file=sys.stderr)

    print("\n[SUMMARY]")
    print(f"Written JSON files: {written}")
    print(f"No detections skipped: {empty_count}")
    print(f"Failed: {failed}")
    print(f"Already labeled skipped: {len(skipped)}")

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
