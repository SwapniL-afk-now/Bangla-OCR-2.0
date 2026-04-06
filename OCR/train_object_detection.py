#!/usr/bin/env python3
"""
Fine-tune Qwen3-VL-2B-Instruct for text line detection (object detection/grounding)
on Bangla handwritten document images.

Architecture:
    - Model: Qwen3-VL-2B-Instruct (uses Qwen2_5_VLForConditionalGeneration under the hood)
    - PEFT: LoRA on attention and MLP projections
    - Inference: vLLM 0.16.0 HTTP server (OpenAI-compatible) with hot-reloadable LoRA
    - Training: Custom SFT loop with periodic LoRA sync to vLLM via HTTP API
    - Dataset: swapnillo/BN-HTR-Handwritten-Dataset (line-level bbox annotations)

Pipeline (following egas_agent.py / run_ttt.py pattern):
    1. Create identity LoRA adapter
    2. Launch vLLM HTTP server on GPU 7 with LoRA support
    3. Load training model with same LoRA config
    4. Train loop: forward → backward → optimizer step → sync LoRA to vLLM
    5. Evaluate via vLLM HTTP inference (no model.generate())

Usage:
    # Quick test with 10 pages on GPU 7
    python train_object_detection.py --max_pages 10 --num_epochs 1

    # Full training run
    python train_object_detection.py --num_epochs 3 --batch_size 2

    # Different GPU / port
    python train_object_detection.py --gpu_id 4 --vllm_port 8012

    # With 4-bit quantization (saves GPU memory)
    python train_object_detection.py --use_4bit --grad_accum_steps 8

    # Resume from checkpoint
    python train_object_detection.py --resume_from_checkpoint ./qwen3-vl-line-detector/checkpoint-epoch-2
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import logging
import os
import random
import re
import sys
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Model import with fallback – Qwen3-VL shares the Qwen2.5-VL architecture
# in the transformers library.  Depending on the installed version the class
# may be exported under either name.
# ---------------------------------------------------------------------------
try:
    from transformers import Qwen3VLForConditionalGeneration as QwenVLModel
except ImportError:
    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLModel

from transformers import AutoProcessor, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model
from datasets import load_dataset
import albumentations as A
import atexit
import base64
import requests
import subprocess
import time
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a printed and handwritten document OCR system. "
    "Given a document image, detect every text line in reading order "
    "(top to bottom, left to right) and output the bounding box "
    "followed by the transcribed text for each line."
)
USER_PROMPT = (
    "OCR this  document image. "
    "For each text line, output the bounding box and transcription "
    "in sequential reading order (top to bottom)."
)
BOX_START = "<|box_start|>"
BOX_END = "<|box_end|>"

# Default dataset
DEFAULT_DATASET = "swapnillo/BN-HTR-Handwritten-Dataset"

# vLLM / LoRA HTTP sync defaults
DEFAULT_GPU_ID = 7
DEFAULT_VLLM_PORT = 8010
DEFAULT_GPU_MEM_UTIL = 0.40
DEFAULT_MAX_MODEL_LEN = 4096
LORA_MODEL_NAME = "active_policy"
DEFAULT_SYNC_INTERVAL = 1  # sync LoRA to vLLM every N optimizer steps


# ===========================================================================
# 1. CLI Argument Parsing
# ===========================================================================


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training configuration."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-VL-2B-Instruct for Bangla text line detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Model ---
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="HuggingFace model identifier for the Qwen3-VL model.",
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        default=False,
        help="Load the model in 4-bit quantization (NF4) to save GPU memory.",
    )

    # --- Dataset ---
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=DEFAULT_DATASET,
        help="HuggingFace dataset with bounding-box annotations.",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="train",
        help="Dataset split to load.",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=None,
        help="Limit the number of page images (for debugging). None = use all.",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.1,
        help="Fraction of pages held out for validation.",
    )

    # --- Output / checkpointing ---
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./qwen3-vl-line-detector",
        help="Directory to save model checkpoints and final weights.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a trainer checkpoint directory to resume training from.",
    )

    # --- LoRA ---
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha.")
    parser.add_argument(
        "--lora_dropout", type=float, default=0.05, help="LoRA dropout."
    )

    # --- Training hyper-parameters ---
    parser.add_argument(
        "--learning_rate", type=float, default=1e-5, help="Peak learning rate."
    )
    parser.add_argument(
        "--num_epochs", type=int, default=3, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size", type=int, default=2, help="Per-device batch size."
    )
    parser.add_argument(
        "--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )

    # --- Image resolution ---
    parser.add_argument(
        "--max_resolution",
        type=int,
        default=896,
        help="Maximum image resolution (longest edge) for Qwen dynamic resolution.",
    )

    # --- vLLM server ---
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=DEFAULT_GPU_ID,
        help="GPU ID for vLLM server and training (default: 7).",
    )
    parser.add_argument(
        "--vllm_port",
        type=int,
        default=DEFAULT_VLLM_PORT,
        help="Port for vLLM OpenAI-compatible HTTP server.",
    )
    parser.add_argument(
        "--gpu_mem_util",
        type=float,
        default=DEFAULT_GPU_MEM_UTIL,
        help="vLLM GPU memory utilization fraction (rest for training model).",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help="Max context length for vLLM server.",
    )
    parser.add_argument(
        "--sync_interval",
        type=int,
        default=DEFAULT_SYNC_INTERVAL,
        help="Sync LoRA adapter to vLLM every N optimizer steps.",
    )

    return parser.parse_args()


# ===========================================================================
# 2. Bounding-Box Utilities
# ===========================================================================


def coco_to_xyxy(bbox: List[float]) -> List[float]:
    """Convert COCO format ``[x, y, width, height]`` to xyxy ``[x1, y1, x2, y2]``."""
    x, y, w, h = bbox
    return [float(x), float(y), float(x + w), float(y + h)]


def is_coco_format(bbox: List[float]) -> bool:
    """Check if bbox is in COCO format [x, y, w, h] vs xyxy [x1, y1, x2, y2].

    A COCO bbox [x, y, w, h] when interpreted as xyxy has x2 = x + w and y2 = y + h.
    For a valid xyxy box, x2 - x1 should equal the 3rd element only if it's xyxy,
    otherwise it's COCO. Also if x2 < x1 or y2 < y1 it indicates negative dimensions
    which would mean it's actually COCO format.
    """
    if len(bbox) != 4:
        return False
    x1, y1, x2, y2 = bbox
    if x2 < x1 or y2 < y1:
        return True
    w, h = x2 - x1, y2 - y1
    bbox_w, bbox_h = bbox[2], bbox[3]
    if abs(bbox_w - w) > 1 or abs(bbox_h - h) > 1:
        return True
    return False


def normalize_bbox(bbox: List[float], format_hint: Optional[str] = None) -> List[float]:
    """Return bbox in xyxy format, auto-detecting or converting as needed."""
    if format_hint == "coco" or (format_hint is None and is_coco_format(bbox)):
        return coco_to_xyxy(bbox)
    return [float(v) for v in bbox]


def validate_bbox(bbox: List[float], img_width: int, img_height: int) -> bool:
    """Return True if the bbox is valid and has non-zero area within image bounds."""
    if len(bbox) != 4:
        return False
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return False
    # At least some part must be within the image
    if x1 >= img_width or y1 >= img_height:
        return False
    if x2 <= 0 or y2 <= 0:
        return False
    return True


def clamp_bbox(bbox: List[float], img_width: int, img_height: int) -> List[float]:
    """Clamp bbox coordinates to image boundaries."""
    x1, y1, x2, y2 = bbox
    return [
        max(0.0, min(x1, float(img_width))),
        max(0.0, min(y1, float(img_height))),
        max(0.0, min(x2, float(img_width))),
        max(0.0, min(y2, float(img_height))),
    ]


def bbox_to_qwen_format(bbox: List[float], img_width: int, img_height: int) -> str:
    """Convert a pixel-level xyxy bbox to Qwen3-VL grounding format.

    The model uses ``<|box_start|>(x1,y1),(x2,y2)<|box_end|>`` with
    integer coordinates normalised to ``[0, 1000]``.

    Args:
        bbox: ``[x1, y1, x2, y2]`` in absolute pixel coordinates.
        img_width: Image width in pixels.
        img_height: Image height in pixels.

    Returns:
        String like ``<|box_start|>(x1,y1),(x2,y2)<|box_end|>``.
    """
    x1, y1, x2, y2 = bbox
    x1_n = int(round(x1 * 1000 / img_width))
    y1_n = int(round(y1 * 1000 / img_height))
    x2_n = int(round(x2 * 1000 / img_width))
    y2_n = int(round(y2 * 1000 / img_height))

    # Clamp to [0, 1000]
    x1_n = max(0, min(1000, x1_n))
    y1_n = max(0, min(1000, y1_n))
    x2_n = max(0, min(1000, x2_n))
    y2_n = max(0, min(1000, y2_n))

    return f"{BOX_START}({x1_n},{y1_n}),({x2_n},{y2_n}){BOX_END}"


def sort_lines_reading_order(
    lines: List[Dict[str, Any]], img_height: int
) -> List[Dict[str, Any]]:
    """Sort line annotations in reading order: top-to-bottom, left-to-right.

    Lines whose vertical centers are within ``row_threshold`` pixels of each
    other are considered on the same row and sorted left-to-right by x1.
    Otherwise rows are sorted top-to-bottom by y-center.

    This is critical for OCR — the model must learn to output bounding boxes
    and transcriptions in the order a human would read the page.
    """
    if not lines:
        return lines

    # Adaptive row threshold: 2% of image height (handles varying line spacing)
    row_threshold = max(img_height * 0.02, 10.0)

    # Sort by vertical center first
    annotated = []
    for ln in lines:
        y_center = (ln["bbox"][1] + ln["bbox"][3]) / 2.0
        x1 = ln["bbox"][0]
        annotated.append((y_center, x1, ln))
    annotated.sort(key=lambda t: t[0])

    # Group into rows by y-center proximity
    rows: list[list] = []
    current_row: list = [annotated[0]]
    for item in annotated[1:]:
        if abs(item[0] - current_row[-1][0]) <= row_threshold:
            current_row.append(item)
        else:
            rows.append(current_row)
            current_row = [item]
    rows.append(current_row)

    # Sort each row left-to-right by x1, then flatten
    sorted_lines: list[Dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        sorted_lines.extend(item[2] for item in row)

    return sorted_lines


def build_detection_target(
    lines: List[Dict[str, Any]], img_width: int, img_height: int
) -> str:
    """Build the OCR target string for a page in reading order.

    Lines are sorted top-to-bottom, left-to-right. Each line produces::

        <|box_start|>(x1,y1),(x2,y2)<|box_end|> actual transcription text

    Multiple lines are joined with `` ; ``.

    Args:
        lines: List of dicts with ``"bbox"`` (xyxy) and ``"text"`` keys.
        img_width: Page image width.
        img_height: Page image height.

    Returns:
        Concatenated OCR target string with bboxes and transcriptions.
    """
    sorted_lines = sort_lines_reading_order(lines, img_height)

    parts: list[str] = []
    for line in sorted_lines:
        box_str = bbox_to_qwen_format(line["bbox"], img_width, img_height)
        text = line.get("text", "").strip()
        if not text:
            text = "[empty]"
        parts.append(f"{box_str} {text}")
    return " ; ".join(parts)


def parse_detection_output(
    text: str, img_width: int, img_height: int
) -> List[Dict[str, Any]]:
    """Parse Qwen3-VL OCR output back to pixel coordinates + transcriptions.

    Input format (sequential, reading order)::

        <|box_start|>(x1,y1),(x2,y2)<|box_end|> transcribed text ; ...

    Output:
        List of ``{"bbox": [x1, y1, x2, y2], "text": "transcribed text"}``
        in the order they appear (which should be reading order).
    """
    results: list[dict[str, Any]] = []
    # Match bbox and capture everything after it until the next bbox or separator
    pattern = r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>\s*([^;]*)"
    for match in re.finditer(pattern, text):
        x1_n, y1_n, x2_n, y2_n = (int(g) for g in match.groups()[:4])
        transcription = match.group(5).strip()
        x1 = x1_n * img_width / 1000
        y1 = y1_n * img_height / 1000
        x2 = x2_n * img_width / 1000
        y2 = y2_n * img_height / 1000
        results.append(
            {
                "bbox": [x1, y1, x2, y2],
                "text": transcription,
            }
        )
    return results


# ===========================================================================
# 3. IoU Computation (for evaluation)
# ===========================================================================


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute Intersection-over-Union between two xyxy bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


# ===========================================================================
# 4. Dataset Loading and Preprocessing
# ===========================================================================


def _detect_column(dataset: Any, candidates: List[str]) -> Optional[str]:
    """Return the first matching column name from *candidates*, or ``None``."""
    available = set(dataset.column_names)
    for c in candidates:
        if c in available:
            return c
    return None


def load_and_preprocess_dataset(
    dataset_name: str,
    split: str,
    max_pages: Optional[int] = None,
    val_split: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load the dataset and group line annotations by page image.

    Returns:
        ``(train_dataset, val_dataset)`` where each element is::

            {
                "page_image": PIL.Image.Image,
                "page_id": str,
                "lines": [{"bbox": [x1,y1,x2,y2], "text": str}, ...]
            }
    """
    logger.info("Loading dataset %s (split=%s) …", dataset_name, split)
    dataset = load_dataset(dataset_name, split=split, trust_remote_code=True)
    logger.info("Dataset features: %s", dataset.features)
    logger.info("Dataset size: %d rows", len(dataset))

    # --- Detect relevant columns ---
    class_col = _detect_column(dataset, ["class", "category", "type"])
    image_id_col = _detect_column(dataset, ["image_id", "page_id", "parent_id", "id"])
    bbox_col = _detect_column(dataset, ["bbox", "bounding_box", "bboxes", "boxes"])
    text_col = _detect_column(dataset, ["text", "transcription", "label", "gt"])
    line_id_col = _detect_column(dataset, ["line_id", "line_number"])

    if class_col is None:
        logger.warning(
            "No 'class' column found — treating all rows as line annotations."
        )
        line_data = dataset
    else:
        logger.info("Filtering for class='line' (column: %s) …", class_col)
        line_data = dataset.filter(lambda x: x[class_col] == "line")
    logger.info("Line annotations: %d rows", len(line_data))

    # --- Determine bbox format from first sample ---
    bbox_format: Optional[str] = None
    if bbox_col and len(line_data) > 0:
        sample_bbox = line_data[0][bbox_col]
        if is_coco_format(sample_bbox):
            bbox_format = "coco"
            logger.info("Detected COCO bbox format [x, y, w, h].")
        else:
            bbox_format = "xyxy"
            logger.info("Detected xyxy bbox format [x1, y1, x2, y2].")

    # --- Load full-image rows for page images ---
    page_images: dict[str, Image.Image] = {}
    if class_col:
        full_image_data = dataset.filter(lambda x: x[class_col] == "full_image")
        logger.info("Full-image rows: %d", len(full_image_data))
        img_col = _detect_column(full_image_data, ["image", "img", "image_path"])
        if img_col is None:
            img_col = _detect_column(
                full_image_data, ["file", "path", "filename", "url"]
            )
        if img_col is None:
            logger.warning(
                "No image column found in full_image rows (tried: image, img, image_path, file, path, filename, url). "
                "Will attempt to use images from line rows as fallback."
            )
        for row_idx, row in enumerate(full_image_data):
            pid = str(row[image_id_col]) if image_id_col else str(row_idx)
            if img_col and img_col in row:
                img = row[img_col]
                if isinstance(img, dict) and "bytes" in img:
                    img = Image.open(io.BytesIO(img["bytes"]))
                if isinstance(img, Image.Image):
                    page_images[pid] = img.convert("RGB")
                elif isinstance(img, str) and os.path.exists(img):
                    try:
                        page_images[pid] = Image.open(img).convert("RGB")
                    except Exception as e:
                        logger.warning("Failed to load image from path %s: %s", img, e)
    elif len(line_data) > 0:
        img_col = _detect_column(
            line_data, ["image", "img", "image_path", "file", "path"]
        )
        if img_col:
            logger.info(
                "Using image column '%s' from line rows as fallback for page images.",
                img_col,
            )
            seen_images: dict[str, Image.Image] = {}
            for row in line_data:
                if img_col in row and isinstance(row[img_col], Image.Image):
                    img = row[img_col]
                    if img not in seen_images:
                        seen_images[img] = str(len(seen_images))
            for img, pid in seen_images.items():
                page_images[pid] = img.convert("RGB")

    # --- Group lines by image_id ---
    # IMPORTANT: Do NOT use line-crop images as page images.
    # The line rows contain cropped sub-images, but bbox coordinates are
    # relative to the full page.  Only full_image rows have the actual page.
    groups: dict[str, List[Dict[str, Any]]] = {}

    for row_idx, row in enumerate(line_data):
        pid = str(row[image_id_col]) if image_id_col else str(row_idx // 10)

        bbox_raw = row[bbox_col] if bbox_col else [0, 0, 0, 0]
        bbox_xyxy = normalize_bbox(bbox_raw, format_hint=bbox_format)
        text = str(row[text_col]) if text_col else ""

        groups.setdefault(pid, []).append(
            {
                "bbox": bbox_xyxy,
                "text": text,
                "line_id": str(row[line_id_col]) if line_id_col else "",
            }
        )

    logger.info("Unique pages with line annotations: %d", len(groups))
    logger.info(
        "Pages with full_image available: %d / %d",
        sum(1 for pid in groups if pid in page_images),
        len(groups),
    )

    # --- Build per-page samples ---
    # Only use pages where we have the actual full page image.
    # Line-crop images cannot be used because bbox coords are page-relative.
    samples: list[dict[str, Any]] = []
    for pid, lines in groups.items():
        if pid not in page_images:
            logger.debug("Skipping page %s — no full_image row available.", pid)
            continue

        page_img = page_images[pid]
        img_w, img_h = page_img.size  # PIL: (width, height)

        # Validate and clamp bboxes
        valid_lines: list[dict[str, Any]] = []
        for ln in lines:
            bbox = clamp_bbox(ln["bbox"], img_w, img_h)
            if not validate_bbox(bbox, img_w, img_h):
                logger.debug("Invalid bbox %s for page %s — skipping.", ln["bbox"], pid)
                continue
            valid_lines.append({"bbox": bbox, "text": ln["text"]})

        if not valid_lines:
            logger.debug("Page %s has 0 valid line bboxes — skipping.", pid)
            continue

        samples.append(
            {
                "page_image": page_img,
                "page_id": pid,
                "lines": valid_lines,
            }
        )

    logger.info("Total usable page samples: %d", len(samples))

    # --- Limit pages if requested ---
    if max_pages is not None and max_pages < len(samples):
        random.seed(seed)
        samples = random.sample(samples, max_pages)
        logger.info("Limited to %d pages (--max_pages).", max_pages)

    # --- Train / val split ---
    random.seed(seed)
    random.shuffle(samples)
    n_val = max(1, int(len(samples) * val_split)) if val_split > 0 else 0
    val_dataset = samples[:n_val]
    train_dataset = samples[n_val:]
    logger.info(
        "Train samples: %d  |  Val samples: %d", len(train_dataset), len(val_dataset)
    )

    return train_dataset, val_dataset


# ===========================================================================
# 5. Image Augmentation (bbox-aware via albumentations)
# ===========================================================================


def get_augmentations(max_resolution: int = 896, is_train: bool = True) -> A.Compose:
    """Return an albumentations transform pipeline that is bbox-aware.

    Uses ``pascal_voc`` (xyxy) format for bounding boxes.
    """
    transforms: list[Any] = [
        A.LongestMaxSize(max_size=max_resolution),
        A.PadIfNeeded(
            min_height=max_resolution,
            min_width=max_resolution,
            border_mode=0,
            fill=255,
        ),
    ]
    if is_train:
        transforms.extend(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=0.15, contrast_limit=0.15, p=0.2
                ),
                A.GaussNoise(var_limit=(10.0, 30.0), p=0.1),
            ]
        )
    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["category_ids"],
            min_visibility=0.05,
        ),
    )


# ===========================================================================
# 6. Model and Processor Loading
# ===========================================================================


def load_model_and_processor(
    model_name: str,
    use_4bit: bool = False,
) -> Tuple[Any, Any]:
    """Load the Qwen3-VL model and its AutoProcessor.

    Returns:
        ``(model, processor)`` tuple.
    """
    logger.info("Loading model and processor: %s", model_name)

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = QwenVLModel.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        model = QwenVLModel.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

    processor = AutoProcessor.from_pretrained(model_name)
    logger.info("Model loaded. dtype=%s  device=%s", model.dtype, model.device)

    return model, processor


# ===========================================================================
# 7. LoRA Configuration
# ===========================================================================


def get_lora_config(r: int = 8, alpha: int = 16, dropout: float = 0.05) -> LoraConfig:
    """Return a PEFT LoRA config targeting the attention and MLP layers."""
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )


# ===========================================================================
# 8. Data Collator
# ===========================================================================


def collate_fn(
    examples: List[Dict[str, Any]],
    processor: Any,
    model: Any,
    transform: Optional[A.Compose] = None,
    max_resolution: int = 896,
) -> Dict[str, torch.Tensor]:
    """Custom data collator for Qwen3-VL object-detection fine-tuning.

    For each sample the collator:
      1. Optionally applies albumentations augmentation (bbox-aware).
      2. Builds a chat-formatted prompt (system + user + image).
      3. Builds the detection target string with ``<|box_start|>…<|box_end|>`` tokens.
      4. Processes everything through the Qwen3-VL ``AutoProcessor``.
      5. Creates ``labels`` by masking prompt / padding / image tokens with ``-100``.

    Returns:
        Dict of tensors: ``input_ids``, ``attention_mask``, ``pixel_values``,
        ``image_grid_thw``, ``labels``.
    """
    from qwen_vl_utils import process_vision_info

    images: list[Image.Image] = []
    prompt_texts: list[str] = []
    target_texts: list[str] = []

    for sample in examples:
        # Deep copy lines to prevent mutation across epochs
        lines = copy.deepcopy(sample["lines"])
        page_image: Image.Image = sample["page_image"]
        img_width, img_height = page_image.size  # PIL (w, h)

        # --- Augmentation ---
        if transform is not None:
            bboxes = [ln["bbox"] for ln in lines]
            category_ids = list(range(len(bboxes)))
            try:
                transformed = transform(
                    image=np.array(page_image),
                    bboxes=bboxes,
                    category_ids=category_ids,
                )
                page_image = Image.fromarray(transformed["image"])
                new_h, new_w = transformed["image"].shape[:2]
                img_width, img_height = new_w, new_h
                # Update bboxes from transform
                for i, new_bbox in enumerate(transformed["bboxes"]):
                    lines[i]["bbox"] = list(new_bbox)
            except Exception as exc:
                logger.warning(
                    "Augmentation failed for page %s: %s — using original.",
                    sample.get("page_id", "?"),
                    exc,
                )

        # --- Build chat messages (system + user) ---
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": page_image},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
        ]

        # --- Build target string ---
        target = build_detection_target(lines, img_width, img_height)

        # --- Apply chat template to get prompt text ---
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        images.append(page_image)
        prompt_texts.append(prompt_text)
        target_texts.append(target)

    # --- Build full texts: prompt + target ---
    full_texts = [p + t for p, t in zip(prompt_texts, target_texts)]

    # --- Process vision info for images ---
    vision_messages = [
        [{"role": "user", "content": [{"type": "image", "image": img}]}]
        for img in images
    ]
    image_inputs, video_inputs = process_vision_info(vision_messages)

    # --- Tokenize and process ---
    inputs = processor(
        text=full_texts,
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )

    # --- Build labels ---
    labels = inputs["input_ids"].clone()

    # Mask padding tokens
    labels[labels == processor.tokenizer.pad_token_id] = -100

    # Mask the prompt portion so loss is only on the target
    # Find the assistant start position in the full tokenized sequence
    assistant_start_tokens = processor.tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    for i in range(labels.shape[0]):
        input_ids_list = inputs["input_ids"][i].tolist()
        # Find the last occurrence of the assistant start sequence
        start_idx = 0
        for j in range(len(input_ids_list) - len(assistant_start_tokens) + 1):
            if (
                input_ids_list[j : j + len(assistant_start_tokens)]
                == assistant_start_tokens
            ):
                start_idx = j + len(assistant_start_tokens)
        # Mask everything before the assistant response
        labels[i, :start_idx] = -100

    # Mask image pad tokens
    img_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if img_token_id is not None and img_token_id != processor.tokenizer.unk_token_id:
        labels[labels == img_token_id] = -100

    # Also mask vision tokens if they exist
    vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    if vision_start_id is not None:
        labels[labels == vision_start_id] = -100
    if vision_end_id is not None:
        labels[labels == vision_end_id] = -100

    inputs["labels"] = labels

    # Move pixel values to model device
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.device)
    if "image_grid_thw" in inputs:
        inputs["image_grid_thw"] = inputs["image_grid_thw"].to(model.device)

    return inputs


# ===========================================================================
# 9. Inference Helper
# ===========================================================================


def run_inference(
    model: Any,
    processor: Any,
    image: Image.Image,
    prompt: str = USER_PROMPT,
    max_new_tokens: int = 1024,
) -> str:
    """Run detection inference on a single page image.

    Args:
        model: The fine-tuned Qwen3-VL model.
        processor: The matching AutoProcessor.
        image: PIL Image of the document page.
        prompt: Detection prompt.
        max_new_tokens: Maximum tokens to generate.

    Returns:
        Raw model output string (may contain ``<|box_start|>…<|box_end|>`` tokens).
    """
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # Trim prompt tokens
    prompt_len = inputs["input_ids"].shape[1]
    output_ids = output_ids[:, prompt_len:]
    output_text = processor.tokenizer.batch_decode(
        output_ids, skip_special_tokens=False
    )[0]
    return output_text


# ===========================================================================
# 10. vLLM Server Management & LoRA HTTP Sync
# ===========================================================================


def _pil_to_base64(image: Image.Image) -> str:
    """Encode a PIL image as a base64 data URL for the vLLM OpenAI-compatible API."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def create_identity_lora(
    model_name: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: List[str],
    output_dir: str,
) -> None:
    """Create an identity (zero-initialized) LoRA adapter for vLLM to serve.

    Same pattern as run_ttt.py: create a PEFT adapter so vLLM can serve it
    under LORA_MODEL_NAME. After GRPO/SFT updates, the weights are overwritten
    and hot-reloaded via HTTP — no server restart needed.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info(
        "Creating identity LoRA adapter at %s (r=%d, alpha=%d)",
        output_dir,
        lora_r,
        lora_alpha,
    )

    model = QwenVLModel.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.save_pretrained(output_dir)
    del peft_model, model
    logger.info("Identity LoRA adapter created.")


def launch_vllm(
    model_name: str,
    gpu_id: int,
    port: int,
    gpu_mem_util: float,
    max_model_len: int,
    lora_adapter_dir: str,
    lora_r: int,
) -> subprocess.Popen:
    """Launch a vLLM 0.16.0 HTTP server with LoRA support on the specified GPU.

    Same pattern as run_ttt.py / egas_agent.py:
      - vLLM serves an OpenAI-compatible API at http://127.0.0.1:PORT/v1
      - LoRA adapter is served under LORA_MODEL_NAME ("active_policy")
      - VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 enables hot-reload via HTTP
    """
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_name,
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        str(max_model_len),
        "--dtype",
        "float16",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--disable-log-requests",
        "--enable-lora",
        "--max-lora-rank",
        str(lora_r),
        "--max-loras",
        "2",
        "--lora-modules",
        f"{LORA_MODEL_NAME}={lora_adapter_dir}",
        "--limit-mm-per-prompt",
        "image=1",
    ]

    logger.info("Launching vLLM server on GPU %d, port %d ...", gpu_id, port)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    # Wait for HTTP health endpoint (up to 300s for model loading)
    for i in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM process died (exit code {proc.returncode})")
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if r.status_code == 200:
                logger.info("vLLM server ready after %ds (PID %d)", i + 1, proc.pid)
                return proc
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)

    proc.terminate()
    raise RuntimeError("vLLM server failed to start within 300s")


def sync_lora_to_vllm(adapter_dir: str, port: int) -> bool:
    """Hot-reload LoRA weights into the running vLLM server via HTTP API.

    Same mechanism as egas_agent.py sync_lora_to_vllm():
      1. Training loop saves updated LoRA weights to adapter_dir
      2. This function calls vLLM's HTTP API to reload the adapter
      3. Next inference round uses the updated model

    Requires: VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
    """
    try:
        resp = requests.post(
            f"http://127.0.0.1:{port}/v1/load_lora_adapter",
            json={
                "lora_name": LORA_MODEL_NAME,
                "lora_path": adapter_dir,
                "load_inplace": True,
            },
            timeout=30,
        )
        if resp.status_code == 200:
            logger.info("LoRA synced to vLLM from %s", adapter_dir)
            return True
        logger.warning("LoRA sync failed: %d %s", resp.status_code, resp.text[:200])
        return False
    except Exception as e:
        logger.warning("LoRA sync error: %s", e)
        return False


def save_lora_and_sync(model: Any, adapter_dir: str, port: int) -> bool:
    """Save LoRA adapter weights to disk and sync to vLLM via HTTP."""
    unwrapped = model
    while hasattr(unwrapped, "module"):
        unwrapped = unwrapped.module
    unwrapped.save_pretrained(adapter_dir)
    ok = sync_lora_to_vllm(adapter_dir, port)
    if not ok:
        logger.warning("LoRA sync failed — retrying once ...")
        time.sleep(1)
        ok = sync_lora_to_vllm(adapter_dir, port)
        if not ok:
            logger.error("LoRA sync failed twice — vLLM is serving stale weights!")
    return ok


def run_inference_vllm(
    port: int,
    image: Image.Image,
    max_tokens: int = 1024,
) -> str:
    """Run detection inference via vLLM HTTP API (OpenAI-compatible).

    Sends the image as base64 in the chat message, same pattern as
    egas_agent.py's llm_call but adapted for vision inputs.
    """
    from openai import OpenAI

    client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY")
    img_url = _pil_to_base64(image)

    response = client.chat.completions.create(
        model=LORA_MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return response.choices[0].message.content or ""


def _sequence_accuracy(gt_texts: List[str], pred_texts: List[str]) -> float:
    """Fraction of predicted lines that match ground truth in order.

    Measures whether the model outputs the correct text in the correct
    sequential position — critical for OCR reading-order correctness.
    """
    n = min(len(gt_texts), len(pred_texts))
    if n == 0:
        return 0.0
    matches = sum(
        1 for g, p in zip(gt_texts[:n], pred_texts[:n]) if g.strip() == p.strip()
    )
    return matches / n


def evaluate_via_vllm(
    val_samples: List[Dict[str, Any]],
    port: int,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate OCR quality using vLLM HTTP inference.

    For each validation sample:
      1. Send page image to vLLM → get OCR output (bbox + text)
      2. Parse bounding boxes and transcriptions
      3. Compute IoU-based precision/recall/mIoU + sequence text accuracy
    """
    total_iou, total_precision, total_recall = 0.0, 0.0, 0.0
    total_seq_acc = 0.0
    n_evaluated = 0

    for sample in val_samples:
        try:
            output = run_inference_vllm(port, sample["page_image"])
            img_w, img_h = sample["page_image"].size
            detections = parse_detection_output(output, img_w, img_h)

            # Sort GT in reading order for fair comparison
            gt_sorted = sort_lines_reading_order(sample["lines"], img_h)
            gt_boxes = [ln["bbox"] for ln in gt_sorted]
            gt_texts = [ln.get("text", "") for ln in gt_sorted]
            pred_boxes = [d["bbox"] for d in detections]
            pred_texts = [d.get("text", "") for d in detections]

            # Sequence text accuracy (order-sensitive)
            total_seq_acc += _sequence_accuracy(gt_texts, pred_texts)

            if gt_boxes and pred_boxes:
                ious: list[float] = []
                matched_preds: set[int] = set()
                for gt in gt_boxes:
                    best_iou = 0.0
                    best_idx = -1
                    for j, pred in enumerate(pred_boxes):
                        if j in matched_preds:
                            continue
                        iou_val = compute_iou(gt, pred)
                        if iou_val > best_iou:
                            best_iou = iou_val
                            best_idx = j
                    ious.append(best_iou)
                    if best_idx >= 0 and best_iou > iou_threshold:
                        matched_preds.add(best_idx)

                tp = len(matched_preds)
                total_precision += tp / len(pred_boxes) if pred_boxes else 0.0
                total_recall += tp / len(gt_boxes) if gt_boxes else 0.0
                total_iou += sum(ious) / len(ious) if ious else 0.0

            n_evaluated += 1
        except Exception as e:
            logger.warning("Eval failed for page %s: %s", sample.get("page_id", "?"), e)

    if n_evaluated > 0:
        return {
            "mean_iou": total_iou / n_evaluated,
            "precision": total_precision / n_evaluated,
            "recall": total_recall / n_evaluated,
            "seq_accuracy": total_seq_acc / n_evaluated,
        }
    return {"mean_iou": 0.0, "precision": 0.0, "recall": 0.0, "seq_accuracy": 0.0}


# ===========================================================================
# 11. Main Training Loop (vLLM-integrated)
# ===========================================================================


def main() -> None:
    args = parse_args()

    # --- GPU setup (must be before any CUDA initialization) ---
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"

    # --- Reproducibility ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0")

    logger.info("=" * 60)
    logger.info("Training Configuration (vLLM-integrated):")
    for k, v in vars(args).items():
        logger.info("  %s = %s", k, v)
    logger.info("  GPU (physical):  %d", args.gpu_id)
    logger.info("  vLLM endpoint:   http://127.0.0.1:%d/v1", args.vllm_port)
    logger.info("  LoRA model name: %s", LORA_MODEL_NAME)
    logger.info("=" * 60)

    # --- Output directory ---
    os.makedirs(args.output_dir, exist_ok=True)

    # --- LoRA adapter directory (shared between training and vLLM) ---
    lora_adapter_dir = os.path.join(args.output_dir, "_live_lora_adapter")
    lora_targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    # --- Step 1: Create identity LoRA adapter for vLLM ---
    logger.info("[1/5] Creating identity LoRA adapter ...")
    create_identity_lora(
        args.model_name,
        args.lora_r,
        args.lora_alpha,
        args.lora_dropout,
        lora_targets,
        lora_adapter_dir,
    )

    # --- Step 2: Launch vLLM HTTP server with LoRA ---
    logger.info("[2/5] Launching vLLM HTTP server ...")
    vllm_proc = launch_vllm(
        model_name=args.model_name,
        gpu_id=args.gpu_id,
        port=args.vllm_port,
        gpu_mem_util=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        lora_adapter_dir=lora_adapter_dir,
        lora_r=args.lora_r,
    )

    def cleanup():
        if vllm_proc and vllm_proc.poll() is None:
            logger.info("Stopping vLLM server (PID %d) ...", vllm_proc.pid)
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()

    atexit.register(cleanup)

    # --- Step 3: Load dataset ---
    logger.info("[3/5] Loading dataset ...")
    train_dataset, val_dataset = load_and_preprocess_dataset(
        dataset_name=args.dataset_name,
        split=args.dataset_split,
        max_pages=args.max_pages,
        val_split=args.val_split,
        seed=args.seed,
    )

    if len(train_dataset) == 0:
        logger.error("No training samples available. Exiting.")
        cleanup()
        sys.exit(1)

    # --- Step 4: Load training model with LoRA ---
    logger.info("[4/5] Loading training model with LoRA ...")
    model, processor = load_model_and_processor(args.model_name, args.use_4bit)

    lora_config = get_lora_config(args.lora_r, args.lora_alpha, args.lora_dropout)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # Load existing adapter weights if resuming
    if args.resume_from_checkpoint and os.path.isdir(args.resume_from_checkpoint):
        adapter_file = os.path.join(
            args.resume_from_checkpoint, "adapter_model.safetensors"
        )
        if os.path.isfile(adapter_file):
            from peft import set_peft_model_state_dict
            import safetensors.torch

            state = safetensors.torch.load_file(adapter_file)
            set_peft_model_state_dict(model, state)
            logger.info("Resumed LoRA weights from %s", args.resume_from_checkpoint)

    # --- Augmentation & collation ---
    train_transform = get_augmentations(args.max_resolution, is_train=True)

    train_collate_fn = partial(
        collate_fn,
        processor=processor,
        model=model,
        transform=train_transform,
        max_resolution=args.max_resolution,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        num_workers=4,
        pin_memory=True,
    )

    # --- Optimizer & scheduler ---
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, eps=1e-8)
    num_batches_per_epoch = len(train_loader)
    num_optim_steps_per_epoch = (
        num_batches_per_epoch + args.grad_accum_steps - 1
    ) // args.grad_accum_steps
    total_optim_steps = max(num_optim_steps_per_epoch * args.num_epochs, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_optim_steps,
    )

    # --- Step 5: Training loop with LoRA sync to vLLM ---
    logger.info("[5/5] Starting training ...")
    logger.info(
        "  %d epochs | %d batches/epoch | sync every %d steps",
        args.num_epochs,
        len(train_loader),
        args.sync_interval,
    )
    logger.info(
        "  vLLM inference: http://127.0.0.1:%d/v1 (model=%s)",
        args.vllm_port,
        LORA_MODEL_NAME,
    )

    global_step = 0
    best_iou = 0.0

    for epoch in range(args.num_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            # Move all tensors to training device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            fwd_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
            if "pixel_values" in batch:
                fwd_kwargs["pixel_values"] = batch["pixel_values"].to(device)
            if "image_grid_thw" in batch:
                fwd_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device)

            # Forward + backward
            outputs = model(**fwd_kwargs)
            loss = outputs.loss / args.grad_accum_steps
            loss.backward()

            epoch_loss += outputs.loss.item()
            n_batches += 1

            # Optimizer step after gradient accumulation
            if (batch_idx + 1) % args.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # Log progress
                if global_step % 10 == 0:
                    avg_loss = epoch_loss / n_batches
                    lr = scheduler.get_last_lr()[0]
                    logger.info(
                        "Epoch %d/%d | Step %d | Loss: %.4f | LR: %.2e",
                        epoch + 1,
                        args.num_epochs,
                        global_step,
                        avg_loss,
                        lr,
                    )

                # Sync LoRA to vLLM periodically
                if global_step % args.sync_interval == 0:
                    logger.info("Syncing LoRA to vLLM (step %d) ...", global_step)
                    save_lora_and_sync(model, lora_adapter_dir, args.vllm_port)
                    torch.cuda.empty_cache()

        # Handle remaining accumulated gradients at end of epoch
        if n_batches % args.grad_accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        # --- Epoch summary ---
        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        logger.info(
            "Epoch %d/%d complete | Avg Loss: %.4f | Steps: %d",
            epoch + 1,
            args.num_epochs,
            avg_epoch_loss,
            global_step,
        )

        # --- Save LoRA and sync to vLLM at end of epoch ---
        save_lora_and_sync(model, lora_adapter_dir, args.vllm_port)

        # --- Save checkpoint ---
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch + 1}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        processor.save_pretrained(ckpt_dir)
        torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
        logger.info("Checkpoint saved: %s", ckpt_dir)

        # --- Evaluate via vLLM HTTP inference ---
        if val_dataset:
            n_eval = min(10, len(val_dataset))
            logger.info("Evaluating %d samples via vLLM ...", n_eval)
            metrics = evaluate_via_vllm(val_dataset[:n_eval], args.vllm_port)
            logger.info(
                "  mIoU: %.4f | Precision: %.4f | Recall: %.4f | SeqAcc: %.4f",
                metrics["mean_iou"],
                metrics["precision"],
                metrics["recall"],
                metrics["seq_accuracy"],
            )
            if metrics["mean_iou"] > best_iou:
                best_iou = metrics["mean_iou"]
                best_dir = os.path.join(args.output_dir, "best_model")
                os.makedirs(best_dir, exist_ok=True)
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
                logger.info("  New best mIoU! Saved to %s", best_dir)

        torch.cuda.empty_cache()

    # --- Save final model ---
    logger.info("Saving final model to %s", args.output_dir)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    # --- Cleanup vLLM server ---
    cleanup()
    logger.info("Training complete. Model saved to: %s", args.output_dir)


if __name__ == "__main__":
    main()
