#!/usr/bin/env python3
"""
Batch PPE compliance check over a directory of images or dataset split.
Generates a CSV report and optionally saves annotated images for violations.
"""

import argparse
import csv
import logging
from pathlib import Path
from typing import List, Dict

import cv2


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def find_dataset_split_dir(split: str) -> Path:
    """Resolve dataset images directory for the given split."""
    base = Path("dataset/images")
    return base / split


def write_csv_report(rows: List[Dict], output_csv: Path) -> None:
    fieldnames = [
        "image",
        "has_person",
        "status",
        "missing_ppe",
        "warnings",
        "detections_total",
    ]
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Batch PPE compliance check")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Directory of images to scan (overrides --split)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "test"],
        default="val",
        help="Dataset split to scan when --dir is not provided",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Confidence threshold for detections",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save reports and annotated images (default: compliance_outputs/<split or custom>)",
    )
    parser.add_argument(
        "--save_all",
        action="store_true",
        help="Save annotated images for all inputs (default: only violations)",
    )

    args = parser.parse_args()

    if args.dir:
        images_dir = Path(args.dir)
        output_root = Path(args.output_dir) if args.output_dir else Path("compliance_outputs") / images_dir.name
    else:
        images_dir = find_dataset_split_dir(args.split)
        output_root = Path(args.output_dir) if args.output_dir else Path("compliance_outputs") / args.split

    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        return 1

    output_root.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_root / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    # Import detector lazily after path checks
    from real_time_detection import PPEDetector, find_latest_model

    model_path = find_latest_model()
    if not model_path:
        logger.error("No trained model found")
        return 1
    logger.info(f"Using model: {model_path}")

    detector = PPEDetector(model_path, confidence_threshold=args.confidence)

    image_paths: List[Path] = sorted(list(images_dir.glob("*.jpg")))
    if not image_paths:
        logger.error(f"No .jpg images found in {images_dir}")
        return 1

    logger.info(f"Scanning {len(image_paths)} images in {images_dir} ...")

    total = 0
    with_person = 0
    compliant = 0
    warnings = 0
    violations = 0
    no_person = 0

    rows: List[Dict] = []

    for img_path in image_paths:
        total += 1
        frame = cv2.imread(str(img_path))
        if frame is None:
            logger.warning(f"Could not load image: {img_path.name}")
            continue

        detections = detector.detect_ppe(frame)
        analysis = detector.analyze_violations(detections)

        has_person = len(detections.get("person", [])) > 0
        status = analysis.get("status", "compliant")
        detection_count = sum(len(v) for v in detections.values())

        if has_person:
            with_person += 1
            if status == "violation":
                violations += 1
            elif status == "warning":
                warnings += 1
            else:
                compliant += 1
        else:
            no_person += 1

        # Save annotated image only for violations unless --save_all
        should_save = args.save_all or (status == "violation")
        if should_save:
            annotated = detector.draw_detections(frame, detections, analysis)
            out_path = annotated_dir / f"{img_path.stem}_annotated.jpg"
            cv2.imwrite(str(out_path), annotated)

        rows.append(
            {
                "image": img_path.name,
                "has_person": int(has_person),
                "status": status,
                "missing_ppe": ",".join(analysis.get("missing_ppe", [])),
                "warnings": ",".join(analysis.get("warnings", [])),
                "detections_total": detection_count,
            }
        )

    # Write CSV report
    csv_path = output_root / "compliance_report.csv"
    write_csv_report(rows, csv_path)

    logger.info("Done.")
    logger.info(
        f"Totals: images={total}, with_person={with_person}, compliant={compliant}, warnings={warnings}, violations={violations}, no_person={no_person}"
    )
    logger.info(f"CSV report: {csv_path}")
    logger.info(f"Annotated images (saved per settings): {annotated_dir}")

    # Exit code: 0 if no violations, else 2 (still success for pipeline visibility)
    return 0 if violations == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

