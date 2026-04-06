# Bangla Page OCR with Latent Region Selection

## Goal

Build a Bangla handwritten **page-level OCR system** from mainly **line- and word-level supervision**, without using an explicit segmentation pipeline at inference time.

The model should learn:

- when it needs more local visual evidence
- where to look on the page
- what zoom level to use
- how to accumulate local readings into a full page transcript
- when to stop

## Problem Setting

Target dataset:

- Hugging Face dataset: `swapnillo/BN-HTR-Handwritten-Dataset`
- single `train` split with `138,342` examples
- features: `class`, `image`, `text`, `bbox`, `image_id`, `line_id`
- observed classes include `full_image`, `line`, and `word`
- examples carry parent-page information through `image_id`
- line-level grouping is exposed through `line_id`

Target backbone:

- Hugging Face model: `Qwen/Qwen3.5-0.8B`
- this is an `Image-Text-to-Text` multimodal model with a vision encoder
- this is a much better starting point than a text-only reasoning-distilled checkpoint

Current setup:

- page images and related line/word crops are already included in the dataset
- the current training signal is still dominated by line/word-level supervision
- full-page transcription remains the desired inference behavior

Observed failure modes:

- on page inputs, the model outputs only one word or one line
- the model sometimes generates extra words
- resolution mismatch hurts page-level reading
- the model learns short-output behavior because word/line samples dominate

## Constraints

- no explicit segmentation pipeline at inference time
- the VLM must decide on its own where to look
- this is a **research problem**, not just an engineering pipeline problem

## Main Hypothesis

The failure is not only due to resolution. It is mainly caused by a mismatch between:

- **training granularity**: mostly word/line supervision
- **test granularity**: full page transcription
- **visual scale**: page text becomes too small after resizing
- **coverage behavior**: the model is never taught how to read the entire page

Therefore, simple fine-tuning is unlikely to solve the full problem.

## Research Direction

The most promising plan is a **VLM-R3-style interactive page reader**:

- keep a strong VLM backbone such as Qwen2.5-VL
- let the model emit latent region-selection actions like crop/zoom
- reinsert the cropped high-resolution patch into the context
- continue decoding until the model completes the page transcript

This satisfies the constraint of **no external segmentation at inference** because the model itself chooses the regions.

## Core Method

### 1. Base Backbone

Start from `Qwen/Qwen3.5-0.8B`.

Why this is a reasonable first choice:

- it is actually multimodal
- it supports image input directly
- it is small enough for rapid research iteration

Important caveat:

- the official model card notes that `Qwen3.5-0.8B` is more prone to thinking loops than larger Qwen3.5 models
- therefore, do not rely heavily on unconstrained long-form thinking during early OCR experiments
- start with constrained action formats and conservative decoding

The first main version should rely on:

- the original page image
- a crop action interface
- interleaved visual-text generation

### 2. Action Space

Define a small set of latent actions:

- `<crop><x1_i><y1_j><x2_k><y2_l></crop>`
- `<zoom level>`
- `<read>`
- `<continue>`
- `<stop>`

Practical interpretation:

- when the model emits a crop command, the system extracts that region from the original page
- the crop is resized at high resolution and appended back into the visual context
- the model can then read from that local evidence

Important revision:

- do **not** predict raw floating-point coordinates as plain text
- predict **discrete location tokens** for the crop box
- this follows the core intuition behind grounded MLLMs such as KOSMOS-2 and region-token approaches such as Groma
- autoregressive VLMs are much more stable when box coordinates are tokenized into a small vocabulary than when they must generate unconstrained numbers

### 2a. Bounding Box Parameterization

For OCR, the crop action should be **line-first**.

Recommended box format:

```text
<crop><x1_042><y1_118><x2_955><y2_164></crop>
```

Where:

- each coordinate is normalized to `[0, 1]`
- each coordinate is quantized into `1000` bins
- the model predicts four classification tokens, not free-form numbers

Why `1000` bins is a good first bet:

- it is precise enough for line boxes on typical page resolutions
- it keeps the output vocabulary manageable
- it avoids fragile digit-by-digit coordinate generation

Decoding rule:

- convert predicted bins back to continuous coordinates by bin center or bin edge
- clamp to valid page bounds
- enforce `x1 < x2` and `y1 < y2`

Line-first refinement policy:

- first predict one **line box**
- crop and read the line
- only allow an optional second-stage tighter **word box** if the model emits `<zoom 2>` or a dedicated refinement action
- do not force word-level box prediction for every step

This matters because your dataset and objective are page OCR, not generic detection:

- line boxes are closer to the final page-reading behavior
- line boxes tolerate minor geometric error better than word boxes
- word-heavy box supervision can bias the model toward short-output behavior

### 3. Output Format

The model should generate page text in ordered chunks, not necessarily all at once.

Possible format:

```text
<think> ... <crop ...> ... </think>
<read>...</read>
<read>...</read>
...
<page_end>
```

At training time, the visible thought content can be minimized if needed. The important part is the **action + read + stop** structure.

### 4. Coverage Mechanism

A major OCR-specific issue is repetition and omission. To reduce this, add a lightweight coverage bias:

- track previously cropped regions
- penalize repeated overlap
- encourage monotonic reading order

This can first be implemented **algorithmically in the reward and training objective**, without changing the core transformer.

An optional later extension is a small learned coverage head.

## Training Data Strategy

### 1. Keep Parent Relationships

For every example, use the dataset fields directly:

- `image_id` as parent page id
- `bbox` as coordinates on the parent page
- `line_id` as line grouping signal
- `text` as transcription target
- `class` to distinguish `full_image`, `line`, and `word`

This is a major advantage because it means the dataset already contains the weak supervision needed for interleaved page-reading traces.

### 2. Create Interleaved Page-Reading Traces

Use the existing page-to-line/word conversion process to build weakly supervised trajectories.

For each page:

1. start from the full page
2. emit a crop corresponding to a line region
3. optionally emit a tighter crop for a word region
4. emit the recognized text span
5. continue until all lines are covered
6. emit stop

This gives you **privileged training supervision** without using segmentation at inference.

### 3. Use Line Crops More Than Word Crops

Line-level supervision should be the main auxiliary signal for page reading.

Why:

- line reading is closer to page reading than isolated word reading
- word-heavy training biases the model toward very short outputs

Recommended bias:

- page traces: high importance
- line crops: medium importance
- word crops: low importance

## Training Stages

### Stage 0: Local OCR Warm Start

Warm-start the recognizer on line and word crops.

Objective:

- strong local transcription ability
- no page reading yet

Important:

- use task tags such as `<word_ocr>` and `<line_ocr>`
- do not mix these with page transcription using the same prompt format

### Stage 1: Interleaved Trace SFT

Supervised fine-tuning on page-reading trajectories.

This is the most important stage.

The model learns:

- how to issue crop actions
- how to read local evidence from page context
- how to continue reading in order
- how to stop after covering the page

This is the closest adaptation of the VLM-R3 idea to OCR.

### Stage 2: Page-Heavy Joint Tuning

Train jointly on:

- page-reading traces
- line OCR
- a smaller amount of word OCR

Use page-heavy sampling so the model does not collapse back to short outputs.

### Stage 3: RL Fine-Tuning

After SFT is stable, use RL only to improve:

- where to look
- when to zoom
- when to stop
- how to avoid repetition

RL should **not** be the starting point.

## Losses and Rewards

### Supervised Losses

Use a weighted objective:

`L_total = L_page + a*L_line + b*L_word + c*L_box + d*L_stop + e*L_order + f*L_cov + g*L_refine`

Where:

- `L_page`: page transcription loss
- `L_line`: line OCR loss
- `L_word`: word OCR loss
- `L_box`: discrete box-token loss for `<x1_*> <y1_*> <x2_*> <y2_*>`
- `L_stop`: stop token loss
- `L_order`: monotonic reading-order regularization

Optional:

- `L_cov`: coverage supervision if page-to-crop alignments are clean
- `L_refine`: optional fine box refinement loss on a small residual offset head

Recommended decomposition:

`L_box = L_x1 + L_y1 + L_x2 + L_y2`

Possible refinement extension after the first stable system:

- keep the four discrete location tokens as the main output
- add a tiny regression head that predicts residual offsets inside each chosen bin
- train that residual head only after discrete box prediction is already stable

This gives a practical two-stage box predictor:

1. coarse but reliable tokenized localization
2. optional fine correction inside the selected bin

### Box Accuracy Targets

The model does **not** need mathematically perfect annotation matching.
It needs OCR-optimal localization.

For that reason, supervise boxes with a line-aware target:

- primary target: the ground-truth line `bbox`
- optional padded target: expand each side by `1%` to `3%` of page width or height to preserve ascenders, descenders, and neighboring stroke context
- use a consistent padding rule during training and evaluation

For difficult long lines:

- allow the model to predict a box slightly larger than the transcript span
- prefer a slightly oversized readable crop over a tight crop that truncates characters

### RL Reward

Use RL after SFT with a reward like:

`R = - CER_page - alpha*repeat_rate - beta*miss_rate - gamma*overlap_rate - delta*num_steps`

Reward components:

- lower page CER is better
- repeated text is penalized
- missed content is penalized
- redundant revisiting of the same region is penalized
- too many actions are penalized mildly

Optional positive bonuses:

- correct page completion
- correct stopping behavior
- good monotonic coverage

Important revision:

- do **not** rely on RL to learn box coordinates from scratch
- learn box prediction mainly through supervised token losses from known `bbox` labels
- use RL only to improve crop sequencing, coverage, stopping, and optional refinement behavior

## Three Experimental Variants

### Variant A: Strong Baseline Without RL

Qwen VLM + crop tool + SFT on interleaved traces.

Purpose:

- test whether good supervision alone is enough

### Variant B: VLM-R3-Style OCR Model

Qwen VLM + crop tool + interleaved SFT + RL.

Purpose:

- main proposed method

### Variant C: Coverage-Aware Extension

Variant B + a small coverage memory or coverage head.

Purpose:

- reduce repetition and omission on long pages

## What Probably Will Not Work Well

- training on mixed page/line/word samples with identical prompt format
- giving only page images resized to a fixed low resolution
- expecting page reading to emerge from crop-only OCR supervision
- starting directly with RL before supervised page-reading traces exist

## Evaluation Plan

Primary metrics:

- page-level CER
- page-level WER
- line-level CER
- line-box IoU
- line-box center-distance error
- crop recall of ground-truth text regions
- repetition rate
- omission rate
- length ratio between prediction and ground truth

Behavioral diagnostics:

- average number of crop actions
- average overlap between consecutive crops
- stop accuracy
- reading-order consistency

OCR-aware box diagnostics:

- CER after cropping with predicted boxes and reading the ground-truth line crop recognizer
- percent of boxes that cut characters at the left or right boundary
- percent of steps requiring word-level refinement
- IoU bucketed by short, medium, and long lines

## Ablation Plan

Essential ablations:

1. crop-only OCR baseline
2. mixed fine-tuning without task tags
3. mixed fine-tuning with task tags
4. interleaved trace SFT without RL
5. interleaved trace SFT with RL
6. with and without coverage regularization
7. line-heavy vs word-heavy auxiliary training

This will clearly show whether gains come from:

- better supervision
- action-based page reading
- RL
- coverage control

## Expected Contribution

The likely contribution is:

**Page-level handwritten Bangla OCR from weak supervision using latent region selection inside a VLM, without explicit segmentation at inference time.**

The paper angle is not "we built a better OCR pipeline."

The paper angle is:

- segmentation is treated as a **latent internal behavior**
- local supervision is used as **privileged training signal**
- page reading is learned through **interleaved action-and-read training**

## Immediate Implementation Plan

### Week 1

- parse the dataset into page-centered groups using `image_id`
- recover ordered line structure using `line_id` and `bbox`
- define prompt and action format
- build page-reading traces directly from `full_image` + `line` + `word` samples

### Week 2

- train Stage 0 local OCR warm start
- train Stage 1 interleaved trace SFT
- evaluate page-level decoding behavior

Suggested early decoding setup for `Qwen/Qwen3.5-0.8B`:

- start in non-thinking mode or tightly constrained thinking mode
- keep temperature low
- use repetition control
- cap reasoning length aggressively to avoid looping

### Week 3

- add page-heavy joint tuning
- measure repetition and omission explicitly
- compare against the current mixed-data baseline

### Week 4

- add RL for crop selection and stopping
- test reward designs for repetition, omission, and coverage
- run main ablations

## Recommended First Bet

If resources are limited, the first serious bet should be:

1. keep Qwen as backbone
2. replace raw coordinate text with **discrete box tokens**
3. add a crop/zoom interaction loop
4. build interleaved page-reading traces from your existing crop metadata
5. train with SFT first
6. only then add RL

That is the most realistic path that is both:

- aligned with your research constraint
- inspired by VLM-R3
- still feasible with your current data

## Minimal-Training, Max-Gain Path

If the goal is specifically:

- **minimal additional training**
- **maximal gain in bounding-box quality**

Then the best first experiment is:

**Variant A with discrete line-box tokens and no RL.**

Concretely:

1. keep the current Qwen backbone
2. keep the interleaved page-reading trace format
3. change `<crop x1 y1 x2 y2>` into tokenized coordinates
4. predict **line boxes only** in the first main run
5. train only with supervised fine-tuning on page traces plus existing line OCR
6. do not add Groma-style architecture changes yet
7. do not add RL yet

Why this is the best tradeoff:

- it reuses the existing `bbox` labels directly
- it avoids costly architectural redesign
- it avoids unstable raw-number coordinate generation
- line boxes are easier to learn than word boxes
- it directly targets the main failure mode: poor region localization on page inputs

Expected practical gain:

- better coordinate stability
- better crop quality for OCR
- better page coverage behavior than crop-free baselines
- much lower implementation and training cost than RL or region-token architecture changes

Recommended order of experiments under limited budget:

1. discrete line-box tokens + interleaved SFT
2. add OCR-aware box metrics
3. add optional word refinement on hard cases
4. only after that, test RL for coverage and stopping
5. only later, consider deeper architectural changes such as localized visual tokenization

## Concrete Revised Recipe

### Model Output Format

Use a constrained interleaved format like:

```text
<page_ocr>
<crop><x1_042><y1_118><x2_955><y2_164></crop>
<read>...</read>
<continue>
<crop><x1_038><y1_171><x2_948><y2_218></crop>
<read>...</read>
...
<stop>
```

Optional refinement form:

```text
<crop><x1_042><y1_118><x2_955><y2_164></crop>
<zoom 2>
<crop><x1_051><y1_120><x2_612><y2_163></crop>
<read>...</read>
```

### Training Curriculum

Stage 0:

- line OCR and word OCR warm start
- no page actions yet
- add a simple auxiliary task that predicts the line `bbox` from the full page plus the target line text

Stage 1:

- supervised page-reading traces
- every `<read>` span is preceded by one line box
- use teacher-forced box tokens derived from known page-relative `bbox`

Stage 2:

- page-heavy joint tuning
- most page steps use line boxes
- only a minority of steps use word refinement

Stage 3:

- RL or DPO-style preference tuning for coverage and stopping
- box token learning stays supervised

### Exact Target Construction

For each page:

1. sort lines by reading order using `line_id` and `bbox`
2. map each line `bbox` to normalized coordinates
3. quantize each coordinate into `1000` bins
4. emit one `<crop>` block before the line transcript
5. optionally insert a second refinement crop for very long or dense lines
6. finish with `<stop>`

### Decoding Constraints

At inference time:

- restrict coordinate outputs to the allowed token set only
- reject malformed boxes
- penalize heavy overlap with already read regions
- bias the next `y1` to be at or below the previous line unless evidence strongly suggests otherwise
- keep temperature low for action tokens

### Best Match to the Literature

The strongest combination for this project is:

- VLM-R3-style interactive page reading for the overall loop
- KOSMOS-2-style location tokens for stable coordinate generation
- Groma-style localized region representations if you later modify the visual stack
- shallow or middle visual features for localization-sensitive heads

This is the best fit because your work needs:

- model-driven region selection
- strong coordinate accuracy from weak supervision
- no external segmentation at inference
- OCR-oriented reading order and coverage

## Assumptions

- the page-to-line/word generation process can provide or recover crop coordinates
- page transcripts can be reconstructed from ordered line transcripts
- inference is allowed to use model-driven crop actions, but not an external segmentation pipeline
