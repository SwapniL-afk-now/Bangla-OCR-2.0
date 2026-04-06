#!/usr/bin/env python3
"""
Quick visual test: draw bounding boxes on page images to verify correctness.

Standalone — does NOT import train_object_detection.py (avoids torch dependency).
Re-implements the dataset loading + bbox logic inline for testing.

Usage:
    python test_bbox_visual.py              # default: 3 pages
    python test_bbox_visual.py --n_pages 10
"""

import os
import io
import sys
import re
import argparse
import random

from PIL import Image, ImageDraw
from datasets import load_dataset

DATASET = "swapnillo/BN-HTR-Handwritten-Dataset"
BOX_START = "<|box_start|>"
BOX_END = "<|box_end|>"


# ---------------------------------------------------------------------------
# Bbox utilities (copied from train_object_detection.py for standalone use)
# ---------------------------------------------------------------------------

def is_coco_format(bbox):
    if len(bbox) != 4:
        return False
    x1, y1, x2, y2 = bbox
    return x2 <= x1 or y2 <= y1


def normalize_bbox(bbox, format_hint=None):
    if format_hint == "coco" or (format_hint is None and is_coco_format(bbox)):
        x, y, w, h = bbox
        return [float(x), float(y), float(x + w), float(y + h)]
    return [float(v) for v in bbox]


def validate_bbox(bbox, img_width, img_height):
    if len(bbox) != 4:
        return False
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return False
    if x1 >= img_width or y1 >= img_height:
        return False
    if x2 <= 0 or y2 <= 0:
        return False
    return True


def clamp_bbox(bbox, img_width, img_height):
    x1, y1, x2, y2 = bbox
    return [
        max(0.0, min(x1, float(img_width))),
        max(0.0, min(y1, float(img_height))),
        max(0.0, min(x2, float(img_width))),
        max(0.0, min(y2, float(img_height))),
    ]


def bbox_to_qwen_format(bbox, img_width, img_height):
    x1, y1, x2, y2 = bbox
    x1_n = max(0, min(1000, int(round(x1 * 1000 / img_width))))
    y1_n = max(0, min(1000, int(round(y1 * 1000 / img_height))))
    x2_n = max(0, min(1000, int(round(x2 * 1000 / img_width))))
    y2_n = max(0, min(1000, int(round(y2 * 1000 / img_height))))
    return f"{BOX_START}({x1_n},{y1_n}),({x2_n},{y2_n}){BOX_END}"


def sort_lines_reading_order(lines, img_height):
    if not lines:
        return lines
    row_threshold = max(img_height * 0.02, 10.0)
    annotated = []
    for ln in lines:
        y_center = (ln["bbox"][1] + ln["bbox"][3]) / 2.0
        x1 = ln["bbox"][0]
        annotated.append((y_center, x1, ln))
    annotated.sort(key=lambda t: t[0])

    rows = []
    current_row = [annotated[0]]
    for item in annotated[1:]:
        if abs(item[0] - current_row[-1][0]) <= row_threshold:
            current_row.append(item)
        else:
            rows.append(current_row)
            current_row = [item]
    rows.append(current_row)

    sorted_lines = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        sorted_lines.extend(item[2] for item in row)
    return sorted_lines


def build_detection_target(lines, img_width, img_height):
    sorted_lines = sort_lines_reading_order(lines, img_height)
    parts = []
    for line in sorted_lines:
        box_str = bbox_to_qwen_format(line["bbox"], img_width, img_height)
        text = line.get("text", "").strip()
        if not text:
            text = "[empty]"
        parts.append(f"{box_str} {text}")
    return " ; ".join(parts)


def parse_detection_output(text, img_width, img_height):
    results = []
    pattern = r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>\s*([^;]*)"
    for match in re.finditer(pattern, text):
        x1_n, y1_n, x2_n, y2_n = (int(g) for g in match.groups()[:4])
        transcription = match.group(5).strip()
        results.append({
            "bbox": [
                x1_n * img_width / 1000,
                y1_n * img_height / 1000,
                x2_n * img_width / 1000,
                y2_n * img_height / 1000,
            ],
            "text": transcription,
        })
    return results


# ---------------------------------------------------------------------------
# Dataset loading (standalone, no torch)
# ---------------------------------------------------------------------------

def load_pages(dataset_name, n_pages=5, seed=42):
    """Load page images + line annotations from the dataset."""
    print(f"Loading dataset {dataset_name} ...")
    raw = load_dataset(dataset_name, split="train", trust_remote_code=True)
    print(f"  Total rows: {len(raw)}")
    print(f"  Columns: {raw.column_names}")

    # Count classes
    classes = {}
    for row in raw:
        c = row.get("class", "unknown")
        classes[c] = classes.get(c, 0) + 1
    print(f"  Class distribution: {classes}")

    # Detect bbox format from first line row
    bbox_format = None
    for row in raw:
        if row.get("class") == "line":
            sample_bbox = row.get("bbox", [0, 0, 0, 0])
            bbox_format = "coco" if is_coco_format(sample_bbox) else "xyxy"
            print(f"  Sample line bbox: {sample_bbox} → format: {bbox_format}")
            break

    # Load full page images
    print("  Loading full_image rows ...")
    page_images = {}
    for row in raw:
        if row.get("class") != "full_image":
            continue
        pid = str(row.get("image_id", ""))
        img = row.get("image")
        if isinstance(img, Image.Image):
            page_images[pid] = img.convert("RGB")
    print(f"  Full page images: {len(page_images)}")

    # Group line annotations by page
    print("  Grouping line annotations ...")
    groups = {}
    for row in raw:
        if row.get("class") != "line":
            continue
        pid = str(row.get("image_id", ""))
        bbox_raw = row.get("bbox", [0, 0, 0, 0])
        bbox_xyxy = normalize_bbox(bbox_raw, format_hint=bbox_format)
        text = str(row.get("text", ""))
        groups.setdefault(pid, []).append({
            "bbox": bbox_xyxy,
            "text": text,
            "line_id": str(row.get("line_id", "")),
        })

    print(f"  Pages with line annotations: {len(groups)}")
    print(f"  Pages with full_image AND lines: {sum(1 for p in groups if p in page_images)}")

    # Build samples
    samples = []
    for pid, lines in groups.items():
        if pid not in page_images:
            continue
        page_img = page_images[pid]
        img_w, img_h = page_img.size
        valid_lines = []
        for ln in lines:
            bbox = clamp_bbox(ln["bbox"], img_w, img_h)
            if validate_bbox(bbox, img_w, img_h):
                valid_lines.append({"bbox": bbox, "text": ln["text"]})
        if valid_lines:
            samples.append({
                "page_image": page_img,
                "page_id": pid,
                "lines": valid_lines,
            })

    print(f"  Usable page samples: {len(samples)}")

    # Sample a few
    if n_pages < len(samples):
        random.seed(seed)
        samples = random.sample(samples, n_pages)

    return samples, raw


# ---------------------------------------------------------------------------
# Drawing + tests
# ---------------------------------------------------------------------------

def draw_bboxes_on_image(page_image, lines, img_height):
    img = page_image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    sorted_lines = sort_lines_reading_order(lines, img_height)

    colors = [
        "#FF0000", "#00AA00", "#0000FF", "#FF8800", "#8800FF",
        "#00AAAA", "#FF00FF", "#888800", "#008888", "#880088",
        "#AA4400", "#4400AA", "#00AA44", "#AA0044", "#44AA00",
    ]

    for i, line in enumerate(sorted_lines):
        x1, y1, x2, y2 = line["bbox"]
        color = colors[i % len(colors)]
        text = line.get("text", "")

        # Draw bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Reading order number (large, visible)
        label = f"#{i+1}"
        draw.rectangle([x1, y1 - 18, x1 + 30, y1], fill=color)
        draw.text((x1 + 2, y1 - 16), label, fill="white")

        # Text label below bbox
        if text:
            short = text[:50] + ("..." if len(text) > 50 else "")
            draw.text((x1 + 2, y2 + 2), short, fill=color)

    return img


def roundtrip_test(lines, img_width, img_height):
    """Build target string → parse it → compare."""
    target_str = build_detection_target(lines, img_width, img_height)
    parsed = parse_detection_output(target_str, img_width, img_height)
    sorted_lines = sort_lines_reading_order(lines, img_height)

    issues = []

    if len(parsed) != len(sorted_lines):
        issues.append(
            f"COUNT MISMATCH: {len(sorted_lines)} ground truth lines → {len(parsed)} parsed back"
        )

    for j, (gt, pred) in enumerate(zip(sorted_lines, parsed)):
        # Bbox tolerance: normalization to [0,1000] introduces rounding
        tol = max(img_width, img_height) / 1000 + 1.5
        for k, (g, p) in enumerate(zip(gt["bbox"], pred["bbox"])):
            if abs(g - p) > tol:
                coord = ["x1", "y1", "x2", "y2"][k]
                issues.append(
                    f"Line #{j+1} bbox.{coord}: gt={g:.1f} parsed={p:.1f} diff={abs(g-p):.1f}"
                )

        gt_text = gt.get("text", "").strip()
        pred_text = pred.get("text", "").strip()
        if gt_text != pred_text:
            # Check if it's a semicolon-in-text issue (our separator)
            issues.append(
                f"Line #{j+1} TEXT MISMATCH:\n"
                f"       gt:     '{gt_text[:60]}'\n"
                f"       parsed: '{pred_text[:60]}'"
            )

    return issues, target_str


def check_line_image_vs_page(raw_dataset, page_id, page_img_size):
    """Check if line images are crops vs full pages."""
    line_sizes = []
    for row in raw_dataset:
        if row.get("class") == "line" and str(row.get("image_id")) == page_id:
            img = row.get("image")
            if isinstance(img, Image.Image):
                line_sizes.append(img.size)
            if len(line_sizes) >= 3:
                break
    return line_sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_pages", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default="./bbox_test_output")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("  Bounding Box Verification Test")
    print("=" * 70)

    # Load
    samples, raw = load_pages(DATASET, args.n_pages)

    if not samples:
        print("\nERROR: No samples loaded!")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  Testing {len(samples)} pages")
    print(f"{'='*70}")

    total_lines = 0
    total_issues = 0

    for i, sample in enumerate(samples):
        pid = sample["page_id"]
        page_img = sample["page_image"]
        lines = sample["lines"]
        img_w, img_h = page_img.size

        print(f"\n--- Page '{pid}' ({img_w}x{img_h}, {len(lines)} lines) ---")
        total_lines += len(lines)

        # Sanity: are line images actually crops (smaller than page)?
        line_img_sizes = check_line_image_vs_page(raw, pid, (img_w, img_h))
        if line_img_sizes:
            print(f"  Line image sizes (first 3): {line_img_sizes}")
            for ls in line_img_sizes:
                if ls[0] >= img_w and ls[1] >= img_h:
                    print(f"  *** WARNING: Line image {ls} is same size as page {img_w}x{img_h}!")

        # Print each bbox
        sorted_lines = sort_lines_reading_order(lines, img_h)
        for j, ln in enumerate(sorted_lines):
            x1, y1, x2, y2 = ln["bbox"]
            w, h = x2 - x1, y2 - y1
            text = ln.get("text", "")
            in_bounds = (x1 >= 0 and y1 >= 0 and x2 <= img_w and y2 <= img_h)
            valid = w > 0 and h > 0

            flags = []
            if not in_bounds:
                flags.append("OUT_OF_BOUNDS")
            if not valid:
                flags.append("ZERO_AREA")
            if w > img_w * 0.95:
                flags.append("VERY_WIDE")
            if h > img_h * 0.3:
                flags.append("VERY_TALL")
            if h < 5:
                flags.append("TOO_SHORT")

            flag_str = f" [{', '.join(flags)}]" if flags else ""
            print(
                f"  #{j+1:2d} [{x1:6.0f},{y1:6.0f},{x2:6.0f},{y2:6.0f}] "
                f"{w:5.0f}x{h:3.0f}px "
                f"'{text[:35]}'{flag_str}"
            )
            if flags:
                total_issues += 1

        # Roundtrip test
        issues, target_str = roundtrip_test(lines, img_w, img_h)
        if issues:
            print(f"\n  ROUNDTRIP ISSUES ({len(issues)}):")
            for issue in issues:
                print(f"    {issue}")
            total_issues += len(issues)
        else:
            print(f"\n  Roundtrip: OK (build → parse → compare: {len(lines)} lines match)")

        # Show target string sample
        print(f"  Target (first 300 chars):")
        print(f"    {target_str[:300]}{'...' if len(target_str) > 300 else ''}")

        # Draw and save
        annotated = draw_bboxes_on_image(page_img, lines, img_h)
        out_path = os.path.join(args.output_dir, f"page_{pid}_bboxes.png")
        annotated.save(out_path)
        print(f"  Saved annotated image: {out_path}")

    # Summary
    print(f"\n{'='*70}")
    print(f"  RESULTS")
    print(f"  Pages tested:  {len(samples)}")
    print(f"  Total lines:   {total_lines}")
    print(f"  Issues found:  {total_issues}")
    if total_issues == 0:
        print(f"  Status:        ALL GOOD")
    else:
        print(f"  Status:        {total_issues} ISSUES — check annotated images in {args.output_dir}/")
    print(f"  Output dir:    {os.path.abspath(args.output_dir)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
