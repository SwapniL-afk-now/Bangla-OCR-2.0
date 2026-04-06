#!/usr/bin/env python3
"""
Validation-only Bangla OCR inference runner for Qwen VL models.

Dataset:
- shadid113/bangla-ocr-dataset

Supported models:
- Qwen/Qwen3-VL-2B-Instruct
- Qwen/Qwen3-VL-4B-Instruct
- Qwen/Qwen3.5-2B
- Qwen/Qwen3.5-4B

Kaggle T4 GPU ready:
- Auto-detects 1 vs 2 GPU setup
- Configurable tensor-parallel size for multi-GPU
- Batch processing for GPU utilization
- Memory-aware loading (reserves 2GiB per T4)
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "shadid113/bangla-ocr-dataset"
DEFAULT_SPLIT = "validation"
DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_PROMPT = "Transcribe the Bangla text in this image exactly as written. Output only the transcription."

SUPPORTED_MODELS = [
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
]


class NotebookFriendlyArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


@dataclass
class OcrSample:
    index: int
    sample_id: str
    image: Image.Image
    reference: str


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u200c", "")
    text = text.strip()
    return re.sub(r"\s+", " ", text)


def levenshtein_distance(seq_a: list[Any], seq_b: list[Any]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, token_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, token_b in enumerate(seq_b, start=1):
            cost = 0 if token_a == token_b else 1
            curr.append(
                min(
                    prev[j] + 1,
                    curr[j - 1] + 1,
                    prev[j - 1] + cost,
                )
            )
        prev = curr
    return prev[-1]


def compute_cer(reference: str, prediction: str) -> float:
    ref_chars = list(normalize_text(reference))
    pred_chars = list(normalize_text(prediction))
    if not ref_chars:
        return 0.0 if not pred_chars else 1.0
    return levenshtein_distance(ref_chars, pred_chars) / len(ref_chars)


def compute_wer(reference: str, prediction: str) -> float:
    ref_words = normalize_text(reference).split()
    pred_words = normalize_text(prediction).split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    return levenshtein_distance(ref_words, pred_words) / len(ref_words)


def compute_aggregate_metrics(samples: list[dict[str, Any]]) -> dict[str, float]:
    total_char_edits = 0
    total_char_ref = 0
    total_word_edits = 0
    total_word_ref = 0
    exact_match_count = 0
    error_count = 0

    for sample in samples:
        if sample.get("error") is not None:
            error_count += 1
            continue

        ref = normalize_text(sample["reference"])
        pred = normalize_text(sample["prediction"])

        ref_chars = list(ref)
        pred_chars = list(pred)
        ref_words = ref.split()
        pred_words = pred.split()

        total_char_edits += levenshtein_distance(ref_chars, pred_chars)
        total_char_ref += len(ref_chars)
        total_word_edits += levenshtein_distance(ref_words, pred_words)
        total_word_ref += len(ref_words)
        exact_match_count += int(ref == pred)

    count = len(samples) - error_count
    cer = total_char_edits / total_char_ref if total_char_ref else 0.0
    wer = total_word_edits / total_word_ref if total_word_ref else 0.0
    exact_match = exact_match_count / count if count else 0.0
    return {
        "num_samples": float(count),
        "num_errors": float(error_count),
        "cer": cer,
        "wer": wer,
        "exact_match_rate": exact_match,
    }


def maybe_resize_image(image: Image.Image, longest_edge: int) -> Image.Image:
    if longest_edge <= 0:
        return image
    width, height = image.size
    current = max(width, height)
    if current <= longest_edge:
        return image
    scale = longest_edge / float(current)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def ensure_pil_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    raise TypeError(f"Unsupported image value type: {type(value)!r}")


def detect_model_family(model_name: str) -> str:
    if model_name.startswith("Qwen/Qwen3.5-"):
        return "qwen3_5"
    if model_name.startswith("Qwen/Qwen3-VL-"):
        return "qwen3_vl"
    raise ValueError(f"Unsupported model: {model_name}")


def running_in_notebook() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def clean_argv(argv: Optional[list[str]] = None) -> list[str]:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cleaned: list[str] = []
    for arg in raw_args:
        if arg.endswith(".json") and "jupyter/runtime/kernel-" in arg:
            continue
        if arg == "-f":
            continue
        cleaned.append(arg)
    return cleaned


def save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def maybe_print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def choose_device_map(
    use_all_gpus: bool = True,
    tensor_parallel_size: int = 0,
) -> Any:
    try:
        import torch
    except Exception:
        return None

    if not torch.cuda.is_available():
        return None

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    gpu_count = torch.cuda.device_count()

    if world_size > 1:
        return {"": local_rank}

    if tensor_parallel_size > 1:
        return None

    if use_all_gpus and gpu_count > 1:
        return "balanced"
    return {"": 0}


def choose_max_memory(use_all_gpus: bool = True) -> Optional[dict[Any, str]]:
    try:
        import torch
    except Exception:
        return None

    if not torch.cuda.is_available():
        return None

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    gpu_count = torch.cuda.device_count()
    if world_size > 1 or not use_all_gpus or gpu_count <= 1:
        return None

    max_memory: dict[Any, str] = {}
    for gpu_index in range(gpu_count):
        total_gib = int(
            torch.cuda.get_device_properties(gpu_index).total_memory // (1024**3)
        )
        reserved_gib = 2 if total_gib >= 16 else (2 if total_gib >= 12 else 1)
        usable_gib = max(1, total_gib - reserved_gib)
        max_memory[gpu_index] = f"{usable_gib}GiB"
    return max_memory


def get_runtime_device_summary() -> dict[str, Any]:
    try:
        import torch
    except Exception:
        return {"cuda_available": False, "gpu_count": 0}

    gpu_names: list[str] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            try:
                gpu_names.append(torch.cuda.get_device_name(index))
            except Exception:
                gpu_names.append(f"cuda:{index}")

    return {
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": gpu_names,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
    }


def resolve_torch_dtype(dtype_name: str) -> Any:
    import torch

    if dtype_name == "auto":
        return "auto"
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


@dataclass
class LoadedBackend:
    family: str
    model_name: str
    model: Any
    processor: Any
    device: Any
    floating_dtype: Any


def load_backend(args: argparse.Namespace) -> LoadedBackend:
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig

    family = detect_model_family(args.model)
    torch_dtype = resolve_torch_dtype(args.dtype)
    device_map = choose_device_map(args.use_all_gpus, args.tensor_parallel_size)
    max_memory = choose_max_memory(args.use_all_gpus)

    common_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "device_map": device_map,
    }
    if max_memory is not None:
        common_kwargs["max_memory"] = max_memory

    common_kwargs["attn_implementation"] = args.attn_implementation

    if args.load_in_4bit:
        common_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        common_kwargs["torch_dtype"] = torch_dtype

    if family == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=False)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, **common_kwargs
        )
    elif family == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=False)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, **common_kwargs
        )

    if hasattr(model, "eval"):
        model.eval()

    primary_device = next(model.parameters()).device
    float_dtype = torch.float16 if args.dtype == "auto" else torch_dtype
    if float_dtype == "auto":
        float_dtype = torch.float16

    return LoadedBackend(
        family=family,
        model_name=args.model,
        model=model,
        processor=processor,
        device=primary_device,
        floating_dtype=float_dtype,
    )


def move_inputs_to_device(batch: Any, device: Any, floating_dtype: Any) -> Any:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "is_floating_point") and value.is_floating_point():
            moved[key] = value.to(device=device, dtype=floating_dtype)
        elif hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def decode_generation(processor: Any, generated_ids: Any) -> str:
    if hasattr(processor, "batch_decode"):
        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
    else:
        text = processor.decode(generated_ids[0], skip_special_tokens=True)
    return text.strip()


def build_messages(image: Image.Image, prompt: str) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "image", "image": image}]
    if prompt.strip():
        content.append({"type": "text", "text": prompt.strip()})
    return [{"role": "user", "content": content}]


def build_messages_batch(
    images: list[Image.Image], prompt: str
) -> list[list[dict[str, Any]]]:
    return [build_messages(img, prompt) for img in images]


def generate_transcription(
    backend: LoadedBackend,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int,
) -> str:
    import torch

    messages = build_messages(image, prompt)
    inputs = backend.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = move_inputs_to_device(inputs, backend.device, backend.floating_dtype)

    with torch.inference_mode():
        generated_ids = backend.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    prompt_length = inputs["input_ids"].shape[1]
    trimmed_ids = generated_ids[:, prompt_length:]
    return decode_generation(backend.processor, trimmed_ids)


def generate_batch_transcriptions(
    backend: LoadedBackend,
    images: list[Image.Image],
    prompt: str,
    max_new_tokens: int,
    batch_size: int = 4,
) -> list[str]:
    import torch

    results: list[str] = []
    for i in range(0, len(images), batch_size):
        batch_images = images[i : i + batch_size]
        batch_messages = build_messages_batch(batch_images, prompt)

        texts = [
            backend.processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            for msgs in batch_messages
        ]

        input_ids = torch.cat([t["input_ids"] for t in texts], dim=0)
        attention_mask = torch.cat([t["attention_mask"] for t in texts], dim=0)

        batch_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        batch_inputs = move_inputs_to_device(
            batch_inputs, backend.device, backend.floating_dtype
        )

        if "pixel_values" in texts[0]:
            pixel_values = torch.cat([t["pixel_values"] for t in texts], dim=0)
            batch_inputs["pixel_values"] = pixel_values.to(backend.device)
        if "image_grid_thw" in texts[0]:
            image_grid_thw = torch.cat([t["image_grid_thw"] for t in texts], dim=0)
            batch_inputs["image_grid_thw"] = image_grid_thw.to(backend.device)

        with torch.inference_mode():
            generated_ids = backend.model.generate(
                **batch_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        prompt_lengths = [t["input_ids"].shape[1] for t in texts]
        for j, pl in enumerate(prompt_lengths):
            trimmed = generated_ids[j, pl:]
            results.append(decode_generation(backend.processor, trimmed.unsqueeze(0)))

    return results


def detect_image_column(dataset: Any, explicit_column: Optional[str]) -> str:
    if explicit_column:
        if explicit_column not in dataset.column_names:
            raise ValueError(
                f"Image column '{explicit_column}' not found in dataset columns {dataset.column_names}"
            )
        return explicit_column

    image_candidates = ["image", "img", "image_path", "image_file"]
    for candidate in image_candidates:
        if candidate in dataset.column_names:
            return candidate

    for column_name in dataset.column_names:
        feature = dataset.features[column_name]
        if feature.__class__.__name__.lower() == "image":
            return column_name

    raise ValueError(f"Could not detect an image column from {dataset.column_names}")


def detect_text_column(dataset: Any, explicit_column: Optional[str]) -> str:
    if explicit_column:
        if explicit_column not in dataset.column_names:
            raise ValueError(
                f"Text column '{explicit_column}' not found in dataset columns {dataset.column_names}"
            )
        return explicit_column

    text_candidates = [
        "text",
        "transcription",
        "label",
        "labels",
        "ground_truth",
        "gt",
        "target",
        "answer",
        "ocr",
    ]
    for candidate in text_candidates:
        if candidate in dataset.column_names:
            return candidate

    for column_name in dataset.column_names:
        if column_name.lower() in {"id", "image_id", "file_name", "filename", "path"}:
            continue
        feature = dataset.features[column_name]
        if (
            feature.__class__.__name__.lower() == "value"
            and getattr(feature, "dtype", None) == "string"
        ):
            return column_name

    raise ValueError(f"Could not detect a text column from {dataset.column_names}")


def detect_id_column(dataset: Any, explicit_column: Optional[str]) -> Optional[str]:
    if explicit_column:
        if explicit_column not in dataset.column_names:
            raise ValueError(
                f"ID column '{explicit_column}' not found in dataset columns {dataset.column_names}"
            )
        return explicit_column

    for candidate in ["id", "image_id", "file_name", "filename", "name"]:
        if candidate in dataset.column_names:
            return candidate
    return None


def load_validation_samples(
    args: argparse.Namespace,
) -> tuple[list[OcrSample], dict[str, Any]]:
    from datasets import get_dataset_split_names, load_dataset

    available_splits = get_dataset_split_names(args.dataset)
    if args.split not in available_splits:
        raise ValueError(
            f"Split '{args.split}' not found in dataset '{args.dataset}'. Available splits: {available_splits}"
        )

    dataset = load_dataset(args.dataset, split=args.split)
    image_column = detect_image_column(dataset, args.image_column)
    text_column = detect_text_column(dataset, args.text_column)
    id_column = detect_id_column(dataset, args.id_column)

    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    samples: list[OcrSample] = []
    for index, row in enumerate(dataset):
        sample_id = str(row[id_column]) if id_column else str(index)
        image = maybe_resize_image(
            ensure_pil_image(row[image_column]), args.longest_edge
        )
        reference = str(row[text_column])
        samples.append(
            OcrSample(
                index=index,
                sample_id=sample_id,
                image=image,
                reference=reference,
            )
        )

    dataset_info = {
        "dataset": args.dataset,
        "split": args.split,
        "num_samples": len(samples),
        "image_column": image_column,
        "text_column": text_column,
        "id_column": id_column,
        "available_splits": available_splits,
    }
    return samples, dataset_info


def run_validation(args: argparse.Namespace) -> dict[str, Any]:
    samples, dataset_info = load_validation_samples(args)
    backend = load_backend(args)

    device_map = choose_device_map(args.use_all_gpus, args.tensor_parallel_size)
    max_memory = choose_max_memory(args.use_all_gpus)

    predictions: list[dict[str, Any]] = []

    if args.batch_size > 1:
        logger.info("Running in batch mode (batch_size=%d) ...", args.batch_size)
        images = [s.image for s in samples]
        try:
            transcriptions = generate_batch_transcriptions(
                backend=backend,
                images=images,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )
            for sample, prediction in zip(samples, transcriptions):
                predictions.append(
                    {
                        "index": sample.index,
                        "sample_id": sample.sample_id,
                        "reference": sample.reference,
                        "prediction": prediction,
                        "cer": compute_cer(sample.reference, prediction),
                        "wer": compute_wer(sample.reference, prediction),
                    }
                )
        except Exception as e:
            logger.warning(
                "Batch processing failed, falling back to single-sample: %s", e
            )
            for sample in samples:
                try:
                    prediction = generate_transcription(
                        backend=backend,
                        image=sample.image,
                        prompt=args.prompt,
                        max_new_tokens=args.max_new_tokens,
                    )
                    predictions.append(
                        {
                            "index": sample.index,
                            "sample_id": sample.sample_id,
                            "reference": sample.reference,
                            "prediction": prediction,
                            "cer": compute_cer(sample.reference, prediction),
                            "wer": compute_wer(sample.reference, prediction),
                        }
                    )
                except Exception as exc:
                    logger.warning("Sample %s failed: %s", sample.sample_id, exc)
                    predictions.append(
                        {
                            "index": sample.index,
                            "sample_id": sample.sample_id,
                            "reference": sample.reference,
                            "prediction": "[ERROR]",
                            "cer": 1.0,
                            "wer": 1.0,
                            "error": str(exc),
                        }
                    )
    else:
        for sample in samples:
            try:
                prediction = generate_transcription(
                    backend=backend,
                    image=sample.image,
                    prompt=args.prompt,
                    max_new_tokens=args.max_new_tokens,
                )
                predictions.append(
                    {
                        "index": sample.index,
                        "sample_id": sample.sample_id,
                        "reference": sample.reference,
                        "prediction": prediction,
                        "cer": compute_cer(sample.reference, prediction),
                        "wer": compute_wer(sample.reference, prediction),
                    }
                )
            except Exception as exc:
                logger.warning("Sample %s failed: %s", sample.sample_id, exc)
                predictions.append(
                    {
                        "index": sample.index,
                        "sample_id": sample.sample_id,
                        "reference": sample.reference,
                        "prediction": "[ERROR]",
                        "cer": 1.0,
                        "wer": 1.0,
                        "error": str(exc),
                    }
                )

    metrics = compute_aggregate_metrics(predictions)
    payload = {
        "mode": "validation-inference",
        "dataset_info": dataset_info,
        "model": args.model,
        "model_family": backend.family,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "tensor_parallel_size": args.tensor_parallel_size,
        "use_all_gpus": args.use_all_gpus,
        "device_map_strategy": str(device_map),
        "max_memory": max_memory,
        "runtime_devices": get_runtime_device_summary(),
        "metrics": metrics,
        "predictions": predictions,
    }
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = NotebookFriendlyArgumentParser(
        description="Run OCR inference on shadid113/bangla-ocr-dataset and compute CER/WER."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--output", default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--longest-edge", type=int, default=1540)
    parser.add_argument("--image-column", default=None)
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--id-column", default=None)
    parser.add_argument(
        "--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="fp16"
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Attention implementation passed to from_pretrained.",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference. 1 = single sample (default). >1 = batch processing.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=0,
        help="0=auto based on model size (2B->1, 4B+->2), 1=single GPU, 2=2-GPU tensor parallel on Kaggle T4.",
    )
    parser.set_defaults(use_all_gpus=True)
    parser.add_argument("--use-all-gpus", dest="use_all_gpus", action="store_true")
    parser.add_argument("--no-use-all-gpus", dest="use_all_gpus", action="store_false")
    return parser


def print_notebook_help(parser: argparse.ArgumentParser) -> None:
    parser.print_help()
    print()
    print("Notebook usage examples:")
    print("  from bangla_vlm_ocr import run_validation_notebook")
    print("  run_validation_notebook()")
    print("  run_validation_notebook(model='Qwen/Qwen3-VL-2B-Instruct')")
    print("  run_validation_notebook(model='Qwen/Qwen3.5-4B', load_in_4bit=True)")
    print("  run_validation_notebook(batch_size=4, tensor_parallel_size=2)")


def build_argv(**kwargs: Any) -> list[str]:
    negative_boolean_flags = {
        "use_all_gpus": "--no-use-all-gpus",
    }
    argv: list[str] = []
    for key, value in kwargs.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            elif key in negative_boolean_flags:
                argv.append(negative_boolean_flags[key])
            continue
        if value is None:
            continue
        argv.extend([flag, str(value)])
    return argv


def run_validation_notebook(**kwargs: Any) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(build_argv(**kwargs))
    payload = run_validation(args)
    if args.output:
        save_json(args.output, payload)
    maybe_print_json(payload)
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s — %(levelname)s — %(message)s",
    )

    parser = build_parser()
    cleaned_argv = clean_argv(argv)

    if not cleaned_argv:
        if running_in_notebook():
            return 0
        print_notebook_help(parser)
        return 0

    try:
        args = parser.parse_args(cleaned_argv)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        print(file=sys.stderr)
        print_notebook_help(parser)
        return 2

    payload = run_validation(args)
    if args.output:
        save_json(args.output, payload)
    maybe_print_json(payload)
    return 0


if __name__ == "__main__":
    if running_in_notebook():
        main()
    else:
        raise SystemExit(main())
