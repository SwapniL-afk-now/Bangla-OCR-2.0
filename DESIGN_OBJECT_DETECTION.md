# Design Document: Fine-Tuning Qwen3-VL-2B-Instruct for Text Line Detection

## Overview

This document describes the architecture for fine-tuning [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) to perform **text line detection** (object detection / grounding) on Bangla handwritten document images. This is the first stage of a larger Bangla handwritten page-level OCR pipeline — before the model can read text, it must learn to localize individual text lines on a page.

The approach is adapted from the HuggingFace cookbook on fine-tuning VLMs for object detection with grounding (originally targeting PaliGemma2), reworked for Qwen3-VL's native grounding token format and chat template.

---

## System Architecture

```mermaid
flowchart TD
    A[Dataset: swapnillo/BN-HTR-Handwritten-Dataset] --> B[Load and Group by image_id]
    B --> C[Build Per-Page Samples]
    C --> D[Custom Data Collator]
    D --> E[Qwen3-VL Processor - AutoProcessor]
    E --> F[Label Masking]
    F --> G[SFTTrainer + LoRA]
    G --> H[Fine-Tuned Model]

    subgraph Data Collator
        D --> D1[Build chat prompt with image]
        D1 --> D2[Build target with box tokens]
        D2 --> D3[Apply image augmentation]
        D3 --> D4[Process with AutoProcessor]
    end

    subgraph Label Masking
        F --> F1[Clone input_ids as labels]
        F1 --> F2[Mask pad tokens with -100]
        F2 --> F3[Mask image tokens with -100]
    end
```

---

## Model

### Base Model

- **Checkpoint**: `Qwen/Qwen3-VL-2B-Instruct`
- **Type**: Vision-Language Model with native grounding support
- **Parameters**: ~2B
- **Vision Encoder**: ViT-based with dynamic resolution support

### Why Qwen3-VL-2B-Instruct

1. **Native grounding tokens** — the model already uses `<|box_start|>` and `<|box_end|>` special tokens for bounding box output, so no custom token addition is needed
2. **Dynamic resolution** — unlike models requiring fixed-size input, Qwen3-VL processes images at their native aspect ratio and resolution, preserving fine details critical for handwritten text line detection
3. **Chat template** — uses the standard `<|im_start|>` / `<|im_end|>` format, making prompt engineering straightforward
4. **Size** — 2B parameters is small enough for LoRA fine-tuning on a single GPU while still being capable

### Grounding Token Format

Qwen3-VL represents bounding boxes using special tokens:

```
<|box_start|>(x1,y1),(x2,y2)<|box_end|>
```

Where:
- `x1, y1` — top-left corner coordinates
- `x2, y2` — bottom-right corner coordinates
- All values are **integers in [0, 1000]**, normalized by image dimensions
- Normalization formula: `x_norm = int(x_pixel / width * 1000)`

---

## Dataset

### Source

- **HuggingFace dataset**: [`swapnillo/BN-HTR-Handwritten-Dataset`](https://huggingface.co/datasets/swapnillo/BN-HTR-Handwritten-Dataset)
- **Split**: `train` with 138,342 examples
- **Classes**: `full_image`, `line`, `word`

### Schema

| Field | Type | Description |
|-------|------|-------------|
| `image_id` | string | Identifier for the parent page image |
| `line_id` | string | Identifier for the text line within a page |
| `image` | Image | The image (page crop, line crop, or word crop) |
| `bbox` | list[float] | Bounding box coordinates on the parent page |
| `text` | string | Transcription of the text content |
| `class` | string | One of `full_image`, `line`, `word` |

### Preprocessing Pipeline

```mermaid
flowchart LR
    A[Raw Dataset] --> B[Filter class=line]
    B --> C[Group by image_id]
    C --> D[Per-Page Samples]
    D --> E[Each sample: page image + N line bboxes]

    subgraph Per-Page Sample
        E --> E1[page_image: PIL Image]
        E --> E2[line_bboxes: list of bbox coords]
        E --> E3[line_texts: list of transcriptions]
    end
```

**Steps:**

1. **Filter** — Keep only rows where `class == "line"` to get line-level annotations
2. **Group** — Group all line annotations by `image_id` so each group represents one page with its line bounding boxes
3. **Construct samples** — Each training sample consists of:
   - The parent page image (loaded from the `full_image` class row or reconstructed)
   - All line bounding boxes for that page
   - Optional: line text transcriptions for auxiliary supervision

### Bounding Box Conversion

Dataset bboxes (assumed pixel-level `[x_min, y_min, x_max, y_max]`) must be converted to Qwen3-VL normalized format:

```python
def bbox_to_qwen_format(bbox: list[float], img_width: int, img_height: int) -> str:
    """Convert pixel bbox to Qwen3-VL normalized format."""
    x1 = int(bbox[0] / img_width * 1000)
    y1 = int(bbox[1] / img_height * 1000)
    x2 = int(bbox[2] / img_width * 1000)
    y2 = int(bbox[3] / img_height * 1000)
    # Clamp to [0, 1000]
    x1, y1 = max(0, min(x1, 1000)), max(0, min(y1, 1000))
    x2, y2 = max(0, min(x2, 1000)), max(0, min(y2, 1000))
    return f"({x1},{y1}),({x2},{y2})"
```

---

## Prompt Design

### System Prompt

```
You are a text line detector. Given a handwritten document image, detect all text lines and output their bounding boxes.
```

### User Prompt

```
Detect all text lines in this handwritten document image.
```

### Target Output Format

Each detected line is represented as:

```
<|box_start|>(x1,y1),(x2,y2)<|box_end|> text line
```

Multiple lines are concatenated:

```
<|box_start|>(x1,y1),(x2,y2)<|box_end|> text line <|box_start|>(x1,y1),(x2,y2)<|box_end|> text line ...
```

### Full Chat Template

```
<|im_start|>system
You are a text line detector. Given a handwritten document image, detect all text lines and output their bounding boxes.<|im_end|>
<|im_start|>user
Detect all text lines in this handwritten document image.<|im_end|>
<|im_start|>assistant
<|box_start|>(x1,y1),(x2,y2)<|box_end|> text line <|box_start|>(x1,y1),(x2,y2)<|box_end|> text line ...<|im_end|>
```

### Rationale

- The prompt is intentionally simple and task-specific — the model only needs to learn detection, not reasoning
- Using `text line` as a label after each box provides semantic grounding and helps the model associate the box with its content type
- The `<|im_start|>` / `<|im_end|>` format is Qwen3-VL's native chat template, ensuring compatibility with the tokenizer

---

## Training Architecture

### LoRA Configuration

Parameter-efficient fine-tuning via LoRA applied to the language model backbone:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `r` | 8 | Sufficient rank for grounding task without overfitting |
| `lora_alpha` | 16 | 2x rank — standard practice for stable training |
| `lora_dropout` | 0.05 | Light regularization |
| `target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | All linear layers in transformer blocks |
| `task_type` | `CAUSAL_LM` | Autoregressive language modeling |
| `bias` | `none` | No bias training for efficiency |

**Why LoRA instead of full fine-tuning:**
- 2B model is manageable but full fine-tuning is still expensive
- Grounding is a focused skill — the model already understands images and text, it just needs to learn the box output format
- LoRA allows easy experimentation with different hyperparameters

### Training Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `per_device_train_batch_size` | 2 | Memory constraint for high-resolution images |
| `gradient_accumulation_steps` | 4 | Effective batch size of 8 |
| `learning_rate` | 1e-5 | Conservative for LoRA fine-tuning |
| `num_train_epochs` | 3 | Sufficient for convergence on detection task |
| `bf16` | True | Mixed precision for speed and memory |
| `optimizer` | AdamW | Default from Trainer — stable convergence |
| `loss` | Causal LM cross-entropy | Standard autoregressive loss |

### Loss Function

Standard autoregressive cross-entropy loss (causal LM loss):

- The model predicts the next token given all previous tokens
- Only the **assistant response tokens** contribute to the loss
- System and user prompt tokens are masked with `-100` in the labels
- Image tokens are also masked with `-100`

```mermaid
flowchart LR
    A[Full Token Sequence] --> B[System Tokens - masked]
    A --> C[User Tokens - masked]
    A --> D[Image Tokens - masked]
    A --> E[Assistant Tokens - LOSS]
    E --> E1[box_start token]
    E --> E2[Coordinate tokens]
    E --> E3[box_end token]
    E --> E4[text line tokens]
```

---

## Data Collator

The custom data collator is the most critical component — it bridges raw dataset samples with the Qwen3-VL processor.

### Collator Flow

```mermaid
flowchart TD
    A[Batch of dataset samples] --> B[For each sample]
    B --> C[Get page image]
    B --> D[Get line bboxes for page]
    C --> E[Build chat messages]
    D --> F[Convert bboxes to Qwen format]
    F --> G[Build target string]
    E --> H[Apply chat template]
    G --> H
    H --> I[Image augmentation]
    I --> J[Process with AutoProcessor]
    J --> K[Clone input_ids as labels]
    K --> L[Mask pad + image tokens with -100]
    L --> M[Return batch tensors]
```

### Step-by-Step

1. **Retrieve page data** — For each sample in the batch, get the page PIL image and its associated line bounding boxes
2. **Build chat messages** — Construct the message list:
   ```python
   messages = [
       {
           "role": "system",
           "content": [{"type": "text", "text": system_prompt}]
       },
       {
           "role": "user",
           "content": [
               {"type": "image", "image": page_image},
               {"type": "text", "text": user_prompt}
           ]
       },
       {
           "role": "assistant",
           "content": [{"type": "text", "text": target_string}]
       }
   ]
   ```
3. **Build target string** — Convert all line bboxes to the Qwen format and concatenate:
   ```python
   target_parts = []
   for bbox in line_bboxes:
       box_str = bbox_to_qwen_format(bbox, img_width, img_height)
       target_parts.append(f"<|box_start|>{box_str}<|box_end|> text line")
   target_string = " ".join(target_parts)
   ```
4. **Image augmentation** — Apply optional augmentations:
   - Resize to max resolution (respecting Qwen3-VL dynamic resolution limits)
   - Optional horizontal flip (with corresponding bbox adjustment)
   - No color jittering (preserves ink contrast)
5. **Process with AutoProcessor** — Use `Qwen2_5_VLProcessor` (via `AutoProcessor.from_pretrained`) to tokenize text and process images
6. **Label construction**:
   - Clone `input_ids` as `labels`
   - Set `labels[labels == pad_token_id] = -100`
   - Set `labels[labels == image_token_id] = -100`
7. **Return** — Dictionary with `input_ids`, `attention_mask`, `pixel_values`, `image_grid_thw`, and `labels`

### Image Augmentation Strategy

| Augmentation | Applied | Notes |
|-------------|---------|-------|
| Resize to max resolution | Yes | Respect dynamic resolution; cap at processor max |
| Horizontal flip | Optional | Must mirror bbox x-coordinates |
| Vertical flip | No | Document orientation must be preserved |
| Color jitter | No | Preserves ink contrast characteristics |
| Rotation | No | Document alignment should not change |
| Gaussian noise | No | Not needed for detection task |

---

## File Structure

The implementation lives in a single training script:

```
ocr/
├── train_object_detection.py    # Main training script
├── bangla_vlm_ocr.py            # Existing OCR inference runner
├── BANGLA_VLM_PAGE_OCR_PLAN.md  # Overall OCR pipeline plan
├── DESIGN_OBJECT_DETECTION.md   # This document
└── requirements.txt             # Project dependencies
```

### `train_object_detection.py` Internal Structure

```mermaid
flowchart TD
    A[train_object_detection.py] --> B[CLI Argument Parsing]
    A --> C[Dataset Loading and Preprocessing]
    A --> D[Bbox Format Conversion Utilities]
    A --> E[Custom Data Collator]
    A --> F[LoRA Configuration]
    A --> G[SFTTrainer Setup and Training]
    A --> H[Evaluation and Inference Utilities]

    subgraph Bbox Utilities
        D --> D1[bbox_to_qwen_format]
        D --> D2[qwen_format_to_bbox]
        D --> D3[denormalize_bbox]
    end

    subgraph Data Collator
        E --> E1[build_chat_messages]
        E --> E1[build_target_string]
        E --> E2[Qwen3VLDataCollator.__call__]
    end

    subgraph Training
        F --> F1[LoraConfig]
        G --> G1[SFTTrainer]
        G --> G2[TrainingArguments]
        G --> G3[trainer.train]
    end

    subgraph Evaluation
        H --> H1[run_inference]
        H --> H2[parse_boxes_from_output]
        H --> H3[compute_iou]
    end
```

### Module Breakdown

| Section | Responsibility |
|---------|---------------|
| **CLI Argument Parsing** | `argparse` with args for model name, dataset, output dir, LoRA rank, epochs, LR, batch size |
| **Dataset Loading** | Load from HF, filter lines, group by page, train/val split |
| **Bbox Utilities** | Convert between pixel coords and Qwen [0,1000] format, clamp, validate |
| **Data Collator** | Build chat messages, process with AutoProcessor, construct labels with masking |
| **LoRA Config** | PEFT LoraConfig with target modules |
| **SFTTrainer** | TRL SFTTrainer with custom data collator, TrainingArguments |
| **Evaluation** | Post-training inference, box parsing, IoU computation |

---

## Dependencies

```
transformers>=4.45.0
datasets
trl
peft
torch
Pillow
albumentations
qwen-vl-utils
accelerate
```

### Dependency Rationale

| Package | Purpose |
|---------|---------|
| `transformers>=4.45.0` | AutoProcessor, Qwen2_5_VLForConditionalGeneration model class |
| `datasets` | Loading and manipulating the HF dataset |
| `trl` | SFTTrainer for supervised fine-tuning |
| `peft` | LoRA configuration and model wrapping |
| `torch` | Backend tensor operations |
| `Pillow` | Image loading and manipulation |
| `albumentations` | Image augmentation pipeline |
| `qwen-vl-utils` | Qwen-VL specific utilities for image processing |
| `accelerate` | Distributed training support |

---

## Training Pipeline Flow

```mermaid
sequenceDiagram
    participant CLI as CLI Args
    participant DS as Dataset
    participant DC as Data Collator
    participant Proc as AutoProcessor
    participant PEFT as LoRA/PEFT
    participant TRL as SFTTrainer

    CLI->>DS: Load dataset with args
    DS->>DS: Filter class=line
    DS->>DS: Group by image_id
    DS->>DS: Train/val split

    CLI->>PEFT: Create LoraConfig
    CLI->>TRL: Create TrainingArguments

    loop Training Steps
        DS->>DC: Batch of page samples
        DC->>DC: Build chat messages + target
        DC->>Proc: Process text + images
        Proc-->>DC: input_ids, attention_mask, pixel_values
        DC->>DC: Mask labels
        DC-->>TRL: Collated batch
        TRL->>TRL: Forward pass + loss
        TRL->>TRL: Backward pass + optimizer step
    end

    TRL->>CLI: Save model + metrics
```

---

## Inference and Evaluation

### Inference Pipeline

1. Load the fine-tuned LoRA model merged with the base model
2. Provide a page image with the detection prompt
3. Parse the model output to extract bounding boxes
4. Optionally filter low-confidence detections

### Box Parsing

```python
import re

def parse_boxes_from_output(text: str) -> list[dict]:
    """Parse Qwen3-VL box format from model output."""
    pattern = r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>"
    matches = re.findall(pattern, text)
    boxes = []
    for x1, y1, x2, y2 in matches:
        boxes.append({
            "x1": int(x1), "y1": int(y1),
            "x2": int(x2), "y2": int(y2)
        })
    return boxes
```

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **IoU** | Intersection over Union between predicted and ground truth boxes |
| **Precision@IoU>0.5** | Fraction of predicted boxes matching a GT box with IoU > 0.5 |
| **Recall@IoU>0.5** | Fraction of GT boxes matched by a prediction with IoU > 0.5 |
| **F1@IoU>0.5** | Harmonic mean of precision and recall |
| **Mean IoU** | Average IoU across all matched pairs |

---

## Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| **High-resolution images exceed GPU memory** | Use gradient checkpointing; cap max resolution in processor |
| **Model generates malformed box coordinates** | Use constrained decoding or post-processing validation with clamping |
| **Uneven number of lines per page** | Pad target sequences; mask padding in loss |
| **Overfitting on small page variety** | LoRA regularization; image augmentation; early stopping |
| **Bbox coordinate drift after augmentation** | Always apply bbox transformations in sync with image transforms |

---

## Future Extensions

1. **Word-level detection** — Extend the same framework to detect individual words by changing the prompt and using word-class annotations
2. **Joint detection + recognition** — Add transcription text after each box for end-to-end training
3. **Multi-scale detection** — Train with varying resolution crops to improve robustness
4. **Integration with OCR pipeline** — Feed detected line boxes into the recognition stage described in [`BANGLA_VLM_PAGE_OCR_PLAN.md`](BANGLA_VLM_PAGE_OCR_PLAN.md)
