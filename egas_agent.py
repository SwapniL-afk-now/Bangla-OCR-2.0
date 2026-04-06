"""
Execution-Guided Adaptive Search (EGAS)
========================================

Novel agentic workflow for mathematical problem solving.

Key innovations over standard Best-of-N + majority voting:
  1. Code execution as zero-cost process reward (replaces trained PRMs)
  2. Cross-path execution-informed generation (paths see earlier results)
  3. Execution-driven adaptive compute allocation (easy=8, hard=20 calls)
  4. Approach-diversity-weighted voting (3 different methods agreeing > 6 copies)

Pipeline:
  Phase 1: Scout (4 paths, 1 round, temp=0.3)
  Phase 2: Execution analysis → difficulty classification (0 LLM calls)
  Phase 3: Informed exploration (adaptive budget, cross-path seeding)
  Phase 4: Execution-weighted selection (0 LLM calls)

Target: Qwen2.5-Math-1.5B-Instruct on AIME24
"""

# ===================================================================
# ENV CONFIG
# ===================================================================
import os
import keyword

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
import time
import json
import warnings
import subprocess
import tempfile
import requests
import numpy as np
import pandas as pd
from openai import OpenAI
from datasets import load_dataset
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

warnings.filterwarnings("ignore")

# ===================================================================
# CONFIG
# ===================================================================
MODEL_NAME = os.environ.get("EGAS_MODEL", "Qwen/Qwen2.5-Math-1.5B-Instruct")
DATASET_NAME = os.environ.get("EGAS_DATASET", "math-ai/aime24")
MAX_MODEL_LEN = int(os.environ.get("EGAS_MAX_MODEL_LEN", "4096"))
MAX_TOKENS_TIR = 1536
N_PROBLEMS = int(os.environ.get("EGAS_N_PROBLEMS", "30"))
VLLM_PORT = int(os.environ.get("EGAS_VLLM_PORT", "8000"))
GPU_ID = int(os.environ.get("EGAS_GPU_ID", "0"))
SKIP_VLLM_LAUNCH = os.environ.get("EGAS_SKIP_VLLM_LAUNCH", "") == "1"
LORA_ADAPTER_DIR = os.environ.get("EGAS_LORA_ADAPTER_DIR", "")
SANDBOX_TIMEOUT = 10
SANDBOX_TIMEOUT_SYMPY = 30
WANDB_PROJECT = os.environ.get("EGAS_WANDB_PROJECT", "egas_math")
WANDB_RUN_NAME = os.environ.get("EGAS_WANDB_RUN_NAME", "")
SELECTION_MODE = os.environ.get("EGAS_SELECTION_MODE", "ecp").strip().lower() or "ecp"
ECP_REWARD_PRIOR = float(os.environ.get("EGAS_ECP_REWARD_PRIOR", "0.15"))


def _parse_eval_k_values(raw_k_values):
    k_values = []
    for token in raw_k_values.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            continue
        if value > 0 and value not in k_values:
            k_values.append(value)
    return k_values or [1, 2, 4, 8, 12, 16]


EVAL_K_VALUES = _parse_eval_k_values(
    os.environ.get("EGAS_EVAL_K_VALUES", "1,2,4,8,12,16")
)

_TEMPLATE_KEEP_TOKENS = set(keyword.kwlist) | {
    "abs",
    "all",
    "any",
    "append",
    "combinations",
    "combinations_with_replacement",
    "enumerate",
    "factorial",
    "float",
    "fractions",
    "gcd",
    "int",
    "itertools",
    "len",
    "list",
    "math",
    "max",
    "min",
    "permutations",
    "pow",
    "print",
    "prod",
    "range",
    "set",
    "sorted",
    "sum",
    "sympy",
}

# EGAS-specific config
SCOUT_PATHS = 4  # Phase 1: scout paths
SCOUT_TEMP = 0.3  # low temp for deterministic scouts
EXPLORE_TEMP = 0.7  # diversity temperature for Phase 3
HIGH_TEMP = 1.0  # max diversity for hard problems

# Adaptive budget per difficulty class
BUDGET_EASY = 4  # Phase 3 paths for easy problems
BUDGET_MEDIUM = 8
BUDGET_HARD = 12
BUDGET_VERY_HARD = 16

# Problem-level parallelism — solve N problems concurrently.
# Each problem spawns ~8-20 internal paths, so total concurrent
# vLLM requests ≈ PROBLEM_BATCH_SIZE × avg_paths ≈ 5×12 = 60.
# vLLM continuous batching handles this efficiently on a single GPU.
PROBLEM_BATCH_SIZE = int(os.environ.get("EGAS_PROBLEM_BATCH_SIZE", "5"))

TIR_SYSTEM = (
    "Please integrate natural language reasoning with programs to solve "
    "the problem above, and put your final answer within \\boxed{}."
)

# ===================================================================
# SUFFIX POOLS — domain-adapted strategies
# ===================================================================
_SCOUT_SUFFIXES = [
    "",  # raw TIR
    "\n\nSolve using sympy.",  # symbolic
    "\n\nWrite a Python program to find the answer.",  # computational
    "\n\nSolve step by step using Python to verify.",  # hybrid
]

_GEOMETRY_SUFFIXES = [
    "\n\nUse coordinate geometry with Python.",
    "\n\nSolve using trigonometry and Python.",
    "\n\nPlace figures on a coordinate plane and compute with Python.",
]

_NUMBER_THEORY_SUFFIXES = [
    "\n\nUse modular arithmetic with Python.",
    "\n\nWrite Python code using number theory.",
    "\n\nEnumerate cases systematically with Python.",
]

_COMBINATORICS_SUFFIXES = [
    "\n\nCount using inclusion-exclusion with Python.",
    "\n\nWrite a Python program to enumerate and count.",
    "\n\nUse generating functions or recursion with Python.",
]

_BRUTE_FORCE_SUFFIXES = [
    "\n\nSearch for the answer by testing all cases with Python.",
    "\n\nWrite a Python brute-force search over possible values.",
    "\n\nEnumerate small cases to find a pattern, then verify with Python.",
]

_GENERIC_SUFFIXES = [
    "",
    "\n\nSolve using sympy.",
    "\n\nWrite a Python program to find the answer.",
    "\n\nSolve by breaking into smaller steps, computing each with Python.",
]


# ===================================================================
# LOW-LEVEL UTILITIES (shared with kaggle_agent.py)
# ===================================================================
def launch_vllm():
    """Start a vLLM OpenAI-compatible server and block until healthy."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(GPU_ID)
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_NAME,
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--dtype",
        "float16",
        "--host",
        "127.0.0.1",
        "--port",
        str(VLLM_PORT),
    ]
    print(f"Starting vLLM server on GPU {GPU_ID} ...")
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
    )
    for _ in range(120):
        try:
            r = requests.get(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=2)
            if r.status_code == 200:
                print("vLLM server ready.")
                return proc
        except requests.exceptions.RequestException:
            time.sleep(1)
    raise RuntimeError("vLLM failed to start within 120 s")


def sync_lora_to_vllm(adapter_dir=None):
    """
    Hot-reload LoRA weights into the running vLLM server via HTTP API.

    After a GRPO training step updates the LoRA adapter weights on disk,
    call this function to make vLLM serve the new weights immediately —
    no server restart needed.

    This is the same mechanism used by lrpo.py (line 1799-1883):
      1. Training loop saves updated LoRA weights to LORA_ADAPTER_DIR
      2. This function calls vLLM's HTTP API to reload the adapter
      3. Next generation round uses the updated model

    Requires: VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 (set by run_egas.sh)
    """
    adapter_dir = adapter_dir or LORA_ADAPTER_DIR
    if not adapter_dir:
        print("  [LoRA sync] No adapter dir configured, skipping")
        return False

    base_url = f"http://127.0.0.1:{VLLM_PORT}"
    try:
        # Reload adapter in-place (vLLM requires load_inplace=True
        # when the adapter name is already registered)
        resp = requests.post(
            f"{base_url}/v1/load_lora_adapter",
            json={
                "lora_name": MODEL_NAME,
                "lora_path": adapter_dir,
                "load_inplace": True,
            },
            timeout=30,
        )
        if resp.status_code == 200:
            print(f"  [LoRA sync] Reloaded adapter from {adapter_dir}")
            return True
        else:
            print(f"  [LoRA sync] Reload failed: {resp.status_code} {resp.text[:200]}")
            return False
    except Exception as e:
        print(f"  [LoRA sync] Error: {e}")
        return False


def _estimate_tokens(messages):
    total_chars = sum(len(m.get("content", "")) for m in messages)
    return int(total_chars / 2.8) + len(messages) * 4


def llm_call(client, messages, max_tokens=MAX_TOKENS_TIR, temperature=0.7, stop=None):
    """Single LLM call with context-aware token budgeting."""

    def _try(msgs, mt):
        kwargs = dict(
            model=MODEL_NAME, messages=msgs, max_tokens=mt, temperature=temperature
        )
        if stop:
            kwargs["stop"] = stop
        return client.chat.completions.create(**kwargs).choices[0].message.content or ""

    prompt_est = _estimate_tokens(messages)
    headroom = MAX_MODEL_LEN - prompt_est - 64
    max_tokens = min(max_tokens, max(headroom, 128))

    try:
        return _try(messages, max_tokens)
    except Exception as e:
        if "maximum context length" in str(e) or "400" in str(e):
            max_tokens = min(max_tokens, MAX_MODEL_LEN // 3)
            try:
                return _try(messages, max_tokens)
            except Exception:
                return ""
        return ""


def parse_boxed(text):
    """Return the content of the *last* \\boxed{...} (nested-brace safe)."""
    results = []
    for m in re.finditer(r"\\boxed\{", text):
        start = m.end()
        depth, i = 1, start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1])
    return results[-1].strip() if results else None


def parse_aime_answer(text):
    """Extract an integer 0-999 from \\boxed{} ONLY."""
    boxed = parse_boxed(text)
    if boxed is not None:
        nums = re.findall(r"-?\d+", boxed)
        if nums:
            val = int(nums[-1])
            if 0 <= val <= 999:
                return val
    return None


def extract_python_blocks(text):
    blocks = re.findall(r"```python\s*\n(.*?)```", text, re.DOTALL)
    return [b.strip() for b in blocks if b.strip()]


_BANNED = re.compile(
    r"(os\.system|subprocess|__import__|exec\s*\("
    r"|open\s*\(|shutil|pathlib|socket|requests|urllib|http\.)",
    re.IGNORECASE,
)


def sandbox_execute(code, timeout=SANDBOX_TIMEOUT):
    """Run code in a subprocess sandbox. Returns (ok, output_str)."""
    if _BANNED.search(code):
        return False, "BLOCKED: banned pattern"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, dir="/tmp"
    ) as f:
        f.write(code)
        tmp = f.name
    try:
        result = subprocess.run(
            ["python3", tmp],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd="/tmp",
        )
        stdout = result.stdout.strip()
        if result.returncode == 0 and stdout:
            return True, stdout[-1000:]
        elif result.returncode == 0:
            return True, "(no output)"
        else:
            return False, f"Error: {result.stderr.strip()[-500:]}"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def parse_number_from_output(output):
    """Extract an integer 0-999 from code output text."""
    last_line = output.strip().split("\n")[-1].strip()
    for text in [last_line, output]:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if nums:
            try:
                val = float(nums[-1])
                v = int(round(val))
                if 0 <= v <= 999:
                    return v
            except (ValueError, OverflowError):
                continue
    return None


def majority_vote(answers):
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0, False
    counter = Counter(valid)
    best, count = counter.most_common(1)[0]
    return best, count, count > len(valid) / 2


def _canonicalize_code_template(code):
    """Collapse code into a lightweight structure signature for clone penalties."""
    if not code:
        return "no_code"

    template = code.lower()
    template = re.sub(r"#.*", "", template)
    template = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "<doc>", template)
    template = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', "<str>", template)
    template = re.sub(r"\b\d+(?:\.\d+)?\b", "<num>", template)

    def _replace_identifier(match):
        token = match.group(0)
        return token if token in _TEMPLATE_KEEP_TOKENS else "<id>"

    template = re.sub(r"\b[a-z_][a-z0-9_]*\b", _replace_identifier, template)
    lines = [re.sub(r"\s+", " ", line).strip() for line in template.splitlines()]
    lines = [line for line in lines if line]
    return " | ".join(lines[:8])[:240] if lines else "no_code"


def _constraint_support_signature(path_result):
    """Return the candidate values a path actually supports."""
    values = []
    answer = path_result.get("answer")
    code_output = path_result.get("code_output")
    if answer is not None:
        values.append(answer)
    if code_output is not None and code_output not in values:
        values.append(code_output)
    return tuple(values)


def executable_constraint_posterior_select(all_results, path_reward_sums=None):
    """
    Infer a posterior over answers from executable support, contradiction,
    and template diversity instead of raw reward totals or answer counts.
    """
    path_reward_sums = path_reward_sums or [0.0] * len(all_results)
    candidate_answers = sorted(
        {
            value
            for result in all_results
            for value in (result.get("answer"), result.get("code_output"))
            if value is not None
        }
    )
    if not candidate_answers:
        return {
            "leader": None,
            "leader_posterior": 0.0,
            "ranked": [],
            "path_details": [],
        }

    template_signatures = [
        _canonicalize_code_template(result.get("code"))
        if result.get("code")
        else (result.get("approach") or "no_code")
        for result in all_results
    ]
    template_counts = Counter(template_signatures)
    template_value_sets = {}
    for template, result in zip(template_signatures, all_results):
        template_value_sets.setdefault(template, set()).update(
            _constraint_support_signature(result)
        )

    path_details = []
    for idx, (result, path_reward, template) in enumerate(
        zip(all_results, path_reward_sums, template_signatures)
    ):
        answer = result.get("answer")
        code_output = result.get("code_output")
        exec_ok = result.get("exec_ok", False)
        boxed_matches_code = (
            answer is not None
            and code_output is not None
            and answer == code_output
        )

        base_weight = 0.20
        if answer is not None:
            base_weight += 0.30
        if code_output is not None:
            base_weight += 0.40
        if exec_ok:
            base_weight += 0.65
        if boxed_matches_code:
            base_weight += 0.55
        elif answer is not None and code_output is not None:
            base_weight -= 0.25

        reward_prior = ECP_REWARD_PRIOR * np.tanh(path_reward / 3.0)
        clone_penalty = 1.0 / np.sqrt(max(template_counts[template], 1))
        dispersion_penalty = 1.0 / (
            1.0 + 0.30 * max(len(template_value_sets.get(template, set())) - 1, 0)
        )
        path_weight = max(base_weight + reward_prior, 0.05) * clone_penalty * dispersion_penalty

        path_details.append(
            {
                "path_idx": idx,
                "answer": answer,
                "code_output": code_output,
                "exec_ok": exec_ok,
                "boxed_matches_code": boxed_matches_code,
                "template": template,
                "template_count": template_counts[template],
                "path_reward": float(path_reward),
                "path_weight": float(path_weight),
                "supported_values": _constraint_support_signature(result),
            }
        )

    answer_stats = {}
    for candidate in candidate_answers:
        support = 0.0
        contradiction = 0.0
        template_support = set()
        executed_template_support = set()
        reward_mass = 0.0
        raw_votes = 0

        for detail in path_details:
            answer = detail["answer"]
            code_output = detail["code_output"]
            path_weight = detail["path_weight"]
            exec_ok = detail["exec_ok"]
            template = detail["template"]
            boxed_matches_code = detail["boxed_matches_code"]

            local_support = 0.0
            local_contradiction = 0.0

            if answer == candidate:
                raw_votes += 1
                local_support += 0.55
            if code_output == candidate:
                local_support += 0.80 if exec_ok else 0.35
            if boxed_matches_code and answer == candidate:
                local_support += 0.70
            if answer is not None and code_output is not None and answer != code_output:
                if candidate == answer:
                    local_contradiction += 0.95
                if candidate == code_output:
                    local_support += 0.20 if exec_ok else 0.05

            if local_support > 0:
                template_support.add(template)
                reward_mass += max(detail["path_reward"], 0.0)
                if exec_ok and code_output == candidate:
                    executed_template_support.add(template)
            if local_contradiction > 0:
                contradiction += path_weight * local_contradiction

            support += path_weight * local_support

        diversity_bonus = 0.35 * np.log1p(len(template_support))
        executed_bonus = 0.45 * np.log1p(len(executed_template_support))
        logit = support - contradiction + diversity_bonus + executed_bonus

        answer_stats[candidate] = {
            "answer": candidate,
            "support": float(support),
            "contradiction": float(contradiction),
            "diversity_bonus": float(diversity_bonus),
            "executed_bonus": float(executed_bonus),
            "reward_mass": float(reward_mass),
            "raw_votes": raw_votes,
            "template_support": len(template_support),
            "executed_template_support": len(executed_template_support),
            "logit": float(logit),
        }

    max_logit = max(stats["logit"] for stats in answer_stats.values())
    exp_scores = {
        candidate: np.exp(stats["logit"] - max_logit)
        for candidate, stats in answer_stats.items()
    }
    normalizer = sum(exp_scores.values()) or 1.0
    ranked = []
    for candidate, stats in sorted(
        answer_stats.items(), key=lambda item: item[1]["logit"], reverse=True
    ):
        posterior = float(exp_scores[candidate] / normalizer)
        enriched = dict(stats)
        enriched["posterior"] = posterior
        ranked.append(enriched)

    return {
        "leader": ranked[0]["answer"],
        "leader_posterior": ranked[0]["posterior"],
        "ranked": ranked,
        "path_details": path_details,
    }


# ===================================================================
# PHASE 1: SCOUT — fast, deterministic exploration
# ===================================================================
def _run_scout_path(client, problem, suffix, temperature=SCOUT_TEMP):
    """
    Single scout path: 1 round of TIR, extract code output + answer.

    Returns dict with:
      answer:       parsed AIME integer or None
      code_output:  raw number from code execution or None
      exec_ok:      bool — did code execute successfully?
      approach:     suffix used (for diversity tracking)
      code:         last code block (for seeding)
      trace:        full generation text
    """
    is_sympy = "sympy" in suffix.lower()
    sb_timeout = SANDBOX_TIMEOUT_SYMPY if is_sympy else SANDBOX_TIMEOUT

    messages = [
        {"role": "system", "content": TIR_SYSTEM},
        {"role": "user", "content": problem + suffix},
    ]
    prompt_messages = [
        {"role": "system", "content": TIR_SYSTEM},
        {"role": "user", "content": problem + suffix},
    ]
    text = llm_call(
        client, prompt_messages, max_tokens=MAX_TOKENS_TIR, temperature=temperature
    )
    if not text:
        return {
            "answer": None,
            "code_output": None,
            "exec_ok": False,
            "approach": suffix,
            "code": None,
            "trace": "",
            "turns": [],
        }

    result = {
        "answer": parse_aime_answer(text),
        "code_output": None,
        "exec_ok": False,
        "approach": suffix,
        "code": None,
        "trace": text,
        "turns": [],
    }

    # Execute code if present
    code_blocks = extract_python_blocks(text)
    if code_blocks:
        code = code_blocks[-1]
        result["code"] = code
        ok, output = sandbox_execute(code, timeout=sb_timeout)
        result["exec_ok"] = ok
        if ok:
            result["code_output"] = parse_number_from_output(output)
            result["raw_output"] = output

    # Store as code_gen turn (scout is single-turn: code generation only)
    result["turns"].append(
        {
            "prompt_messages": prompt_messages,
            "response_text": text,
            "turn_type": "code_gen",
        }
    )

    # If no boxed answer but code output is valid, use code output
    if result["answer"] is None and result["code_output"] is not None:
        result["answer"] = result["code_output"]

    return result


def run_scout_phase(client, problem):
    """
    Phase 1: Launch SCOUT_PATHS scouts in parallel.
    Returns list of scout result dicts.
    """
    results = []
    with ThreadPoolExecutor(max_workers=SCOUT_PATHS) as pool:
        futures = {
            pool.submit(
                _run_scout_path,
                client,
                problem,
                _SCOUT_SUFFIXES[i % len(_SCOUT_SUFFIXES)],
            ): i
            for i in range(SCOUT_PATHS)
        }
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception:
                results.append(
                    {
                        "answer": None,
                        "code_output": None,
                        "exec_ok": False,
                        "approach": "",
                        "code": None,
                        "trace": "",
                    }
                )
    return results


# ===================================================================
# PHASE 2: EXECUTION ANALYSIS — classify difficulty, plan strategy
# ===================================================================
def classify_problem(problem):
    """Keyword heuristic to classify problem domain. Zero LLM calls."""
    text = problem.lower()

    if any(
        kw in text
        for kw in [
            "triangle",
            "circle",
            "angle",
            "polygon",
            "quadrilateral",
            "rectangle",
            "square",
            "parallelogram",
            "trapezoid",
            "perimeter",
            "area",
            "circumscribe",
            "inscribe",
            "tangent",
            "perpendicular",
            "diagonal",
            "midpoint",
            "altitude",
        ]
    ):
        return "geometry"

    if any(
        kw in text
        for kw in [
            "prime",
            "divisor",
            "factor",
            "modulo",
            "mod ",
            "gcd",
            "lcm",
            "congruent",
            "remainder",
            "divides",
            "coprime",
            "digit",
            "base ",
        ]
    ):
        return "number_theory"

    if any(
        kw in text
        for kw in [
            "how many",
            "count",
            "number of ways",
            "permutation",
            "combination",
            "choose",
            "arrangement",
            "subset",
            "partition",
            "distribute",
            "probability",
        ]
    ):
        return "combinatorics"

    return "general"


def analyze_scouts(scout_results):
    """
    Phase 2: Analyze scout execution results.

    Returns:
      difficulty:  "easy" | "medium" | "hard" | "very_hard"
      consensus:   the agreed-upon answer (or None)
      code_values: list of numerical outputs from successful code
      best_code:   code snippet from the best scout (for seeding)
    """
    code_values = []
    answers = []
    best_code = None

    for r in scout_results:
        if r["code_output"] is not None:
            code_values.append(r["code_output"])
            if best_code is None and r["exec_ok"]:
                best_code = r["code"]
        if r["answer"] is not None:
            answers.append(r["answer"])

    n_exec = sum(1 for r in scout_results if r["exec_ok"])

    # Classify difficulty based on execution agreement
    if len(code_values) >= 3:
        counter = Counter(code_values)
        top_val, top_count = counter.most_common(1)[0]
        if top_count >= 3:
            return "easy", top_val, code_values, best_code
        elif top_count >= 2:
            return "medium", top_val, code_values, best_code
        else:
            return "hard", None, code_values, best_code
    elif len(code_values) >= 1:
        # Some code worked, some didn't
        counter = Counter(code_values)
        top_val, top_count = counter.most_common(1)[0]
        if top_count >= 2:
            return "medium", top_val, code_values, best_code
        return "hard", None, code_values, best_code
    else:
        # No code executed successfully
        return "very_hard", None, code_values, best_code


# ===================================================================
# PHASE 3: INFORMED EXPLORATION — cross-path seeding
# ===================================================================
def _build_informed_suffix(difficulty, domain, consensus_val, code_values, best_code):
    """
    Build cross-path-informed suffixes for Phase 3.
    These inject execution results from scouts into later paths' prompts.
    """
    suffixes = []

    if difficulty == "easy":
        # Confirmation: ask for DIFFERENT methods to verify
        suffixes.append(
            f"\n\nA computational approach found the answer {consensus_val}. "
            "Solve using a DIFFERENT method with Python to verify."
        )
        suffixes.append(
            f"\n\nVerify that {consensus_val} is correct by testing it "
            "against the problem conditions with Python."
        )
        # Still include some blind paths for robustness
        suffixes.append("\n\nWrite a Python program to find the answer.")
        suffixes.append("\n\nSolve using sympy.")

    elif difficulty == "medium":
        # Focus on the leading answer but also explore
        vals_str = ", ".join(str(v) for v in set(code_values))
        suffixes.append(
            f"\n\nPrevious computations got [{vals_str}]. "
            "Solve carefully with Python to determine the correct answer."
        )
        if best_code:
            # Seed with successful code approach (truncated)
            code_hint = best_code[:300]
            suffixes.append(
                f"\n\nA partial solution approach:\n```python\n{code_hint}\n```\n"
                "Build on or improve this to find the answer."
            )
        # Domain-specific exploration
        if domain == "geometry":
            suffixes.extend(_GEOMETRY_SUFFIXES[:2])
        elif domain == "number_theory":
            suffixes.extend(_NUMBER_THEORY_SUFFIXES[:2])
        elif domain == "combinatorics":
            suffixes.extend(_COMBINATORICS_SUFFIXES[:2])
        else:
            suffixes.extend(_GENERIC_SUFFIXES[:2])
        # Add brute force
        suffixes.append(_BRUTE_FORCE_SUFFIXES[0])

    elif difficulty == "hard":
        vals_str = (
            ", ".join(str(v) for v in set(code_values)) if code_values else "no results"
        )
        # Maximum diversity — try everything
        suffixes.append(
            f"\n\nPrevious attempts computed [{vals_str}] but disagree. "
            "Try a completely different approach with Python."
        )
        # Domain-specific
        if domain == "geometry":
            suffixes.extend(_GEOMETRY_SUFFIXES)
        elif domain == "number_theory":
            suffixes.extend(_NUMBER_THEORY_SUFFIXES)
        elif domain == "combinatorics":
            suffixes.extend(_COMBINATORICS_SUFFIXES)
        else:
            suffixes.extend(_GENERIC_SUFFIXES)
        # Brute force as fallback
        suffixes.extend(_BRUTE_FORCE_SUFFIXES[:2])
        # Raw retry with high temp
        suffixes.append("")

    else:  # very_hard
        # All code failed — try simpler approaches
        suffixes.append(
            "\n\nPrevious code attempts failed. Write SIMPLE Python code "
            "that avoids complex libraries. Use basic arithmetic and loops."
        )
        suffixes.append(
            "\n\nBreak this into smaller steps. First compute the simplest "
            "sub-result with Python, then build up."
        )
        suffixes.extend(_BRUTE_FORCE_SUFFIXES)
        suffixes.append("\n\nSolve using sympy with simple expressions.")
        suffixes.append(
            "\n\nTry small cases (n=1,2,3,...) to find a pattern with Python."
        )

    return suffixes


def _run_informed_path(client, problem, suffix, temperature):
    """
    Single informed path: strict 2-round TIR.
    R1: generate code, execute
    R2: see output, write \\boxed{}
    """
    is_sympy = "sympy" in suffix.lower()
    sb_timeout = SANDBOX_TIMEOUT_SYMPY if is_sympy else SANDBOX_TIMEOUT

    messages = [
        {"role": "system", "content": TIR_SYSTEM},
        {"role": "user", "content": problem + suffix},
    ]

    result = {
        "answer": None,
        "code_output": None,
        "exec_ok": False,
        "approach": suffix[:60],
        "code": None,
        "boxed_matches_code": False,
        "trace": "",
        # Per-turn data for process reward GRPO
        "turns": [],  # list of {prompt_messages, response_text, turn_type}
    }

    # ---- Round 1: generate code ----
    text = llm_call(
        client, messages, max_tokens=MAX_TOKENS_TIR, temperature=temperature
    )
    if not text:
        return result
    result["trace"] = text

    code_blocks = extract_python_blocks(text)
    if not code_blocks:
        # No code generated — extract answer from CoT and return
        result["answer"] = parse_aime_answer(text)
        return result

    code = code_blocks[-1]
    result["code"] = code
    ok, output = sandbox_execute(code, timeout=sb_timeout)

    if not ok:
        # One retry with error feedback
        messages.append({"role": "assistant", "content": text})
        messages.append(
            {"role": "user", "content": f"Code error:\n{output}\nFix and retry."}
        )
        fix_text = llm_call(
            client, messages, max_tokens=MAX_TOKENS_TIR, temperature=temperature
        )
        if fix_text:
            result["trace"] += f"\n--- Fix ---\n{fix_text}"
            new_blocks = extract_python_blocks(fix_text)
            if new_blocks:
                code = new_blocks[-1]
                result["code"] = code
                ok, output = sandbox_execute(code, timeout=sb_timeout)

    if not ok:
        # Code failed — store Turn 1 as failed
        result["turns"].append(
            {
                "prompt_messages": [
                    {"role": "system", "content": TIR_SYSTEM},
                    {"role": "user", "content": problem + suffix},
                ],
                "response_text": text,
                "turn_type": "code_gen",
            }
        )
        result["answer"] = parse_aime_answer(result["trace"])
        return result

    # Code succeeded
    result["exec_ok"] = True
    result["code_output"] = parse_number_from_output(output)
    result["raw_output"] = output

    # Store Turn 1: code generation
    result["turns"].append(
        {
            "prompt_messages": [
                {"role": "system", "content": TIR_SYSTEM},
                {"role": "user", "content": problem + suffix},
            ],
            "response_text": text,
            "turn_type": "code_gen",
        }
    )

    # ---- Round 2: see output, write boxed ----
    # Clean context: prompt → R1 response → sandbox output
    r2_prompt_messages = [
        {"role": "system", "content": TIR_SYSTEM},
        {"role": "user", "content": problem + suffix},
        {"role": "assistant", "content": text},
        {
            "role": "user",
            "content": (
                f"```output\n{output}\n```\n"
                "Based on this output, state your final answer "
                "as an integer in \\boxed{}."
            ),
        },
    ]
    r2_text = llm_call(
        client, r2_prompt_messages, max_tokens=512, temperature=min(temperature, 0.3)
    )
    if r2_text:
        result["trace"] += f"\n--- Round 2 ---\n{r2_text}"
        result["answer"] = parse_aime_answer(r2_text)

        # Store Turn 2: answer extraction
        result["turns"].append(
            {
                "prompt_messages": r2_prompt_messages,
                "response_text": r2_text,
                "turn_type": "answer_extract",
            }
        )

    # If still no boxed answer, use code output directly
    if result["answer"] is None and result["code_output"] is not None:
        result["answer"] = result["code_output"]

    # Track whether boxed matches code (for evidence weighting)
    if result["answer"] is not None and result["code_output"] is not None:
        result["boxed_matches_code"] = result["answer"] == result["code_output"]

    return result


def run_informed_phase(
    client, problem, difficulty, domain, consensus_val, code_values, best_code
):
    """
    Phase 3: Launch informed exploration paths with adaptive budget.
    """
    budget = {
        "easy": BUDGET_EASY,
        "medium": BUDGET_MEDIUM,
        "hard": BUDGET_HARD,
        "very_hard": BUDGET_VERY_HARD,
    }[difficulty]

    suffixes = _build_informed_suffix(
        difficulty, domain, consensus_val, code_values, best_code
    )

    # Temperature schedule: mix deterministic + diverse + exploratory
    temp_schedule = {
        "easy": [0.3, 0.5, 0.7, 0.7],
        "medium": [0.3, 0.5, 0.7, 0.7, 0.7, 0.9, 0.9, 1.0],
        "hard": [0.3, 0.5, 0.7, 0.7, 0.7, 0.9, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0],
        "very_hard": [
            0.3,
            0.5,
            0.5,
            0.7,
            0.7,
            0.7,
            0.9,
            0.9,
            0.9,
            0.9,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ],
    }[difficulty]

    results = []
    with ThreadPoolExecutor(max_workers=min(budget, 16)) as pool:
        futures = {}
        for i in range(budget):
            suffix = suffixes[i % len(suffixes)]
            temp = temp_schedule[i % len(temp_schedule)]
            fut = pool.submit(_run_informed_path, client, problem, suffix, temp)
            futures[fut] = (i, suffix[:40])

        for fut in as_completed(futures):
            idx, suf_short = futures[fut]
            try:
                r = fut.result()
            except Exception:
                r = {
                    "answer": None,
                    "code_output": None,
                    "exec_ok": False,
                    "approach": suf_short,
                    "code": None,
                    "boxed_matches_code": False,
                    "trace": "",
                }
            results.append(r)
            ans = r["answer"]
            co = r["code_output"]
            ok = r["exec_ok"]
            print(
                f"      P3[{idx}] ans={ans} code_out={co} "
                f"exec={ok} match={r['boxed_matches_code']}"
            )

    return results


# ===================================================================
# REWARD SCORING — Code-PRM per-turn process rewards for GRPO
# ===================================================================
def score_per_turn_rewards(path_result, all_code_outputs, selection_context=None):
    """
    Compute PER-TURN process rewards using code execution signals.

    This is the core Code-PRM innovation: each turn in the multi-turn
    TIR gets its OWN reward based on what that turn actually did.
    Different turns train different skills:
      - Turn 1 (code_gen): "can you write working code?"
      - Turn 2 (answer_extract): "can you read the output correctly?"

    Each turn becomes a separate GRPO training example with its own
    reward. Turns are grouped by turn_type for advantage computation
    (code_gen turns compared against other code_gen turns, etc.)

    Turn 1 — code_gen reward:
      r_exec:        +1.0 code executed  |  0.0 no code  | -0.5 failed
      r_numeric:     +0.5 output is valid AIME integer
      r_consistency: +0.5 output agrees with cross-path mode
      r_selector:    +0.0 .. +0.25 if output aligns with ECP leader
      Range: [-0.5, +2.0]

    Turn 2 — answer_extract reward:
      r_read:        +1.0 \\boxed{} matches own code output (read correctly)
                     +0.0 \\boxed{} produced but wrong
                     -0.5 no \\boxed{} produced
      r_consistency: +0.5 final answer agrees with cross-path mode
      r_selector:    +0.0 .. +0.25 if answer aligns with ECP leader
      Range: [-0.5, +1.5]

    Returns list of (turn_dict, reward, breakdown) for each turn.
    """
    code_out = path_result.get("code_output")
    answer = path_result.get("answer")
    has_code = path_result.get("code") is not None
    exec_ok = path_result.get("exec_ok", False)

    # Cross-path mode for consistency signals
    valid_outputs = [v for v in all_code_outputs if v is not None]
    mode_val, mode_count = None, 0
    if len(valid_outputs) >= 2:
        counter = Counter(valid_outputs)
        mode_val, mode_count = counter.most_common(1)[0]

    selector_answer = None
    selector_bonus = 0.0
    if selection_context:
        selector_answer = selection_context.get("leader")
        selector_bonus = min(
            max(float(selection_context.get("leader_posterior", 0.0)), 0.0), 1.0
        ) * 0.25

    turn_rewards = []

    for turn in path_result.get("turns", []):
        turn_type = turn.get("turn_type", "unknown")

        if turn_type == "code_gen":
            # -- Turn 1: code generation skill --
            r_exec = 0.0
            if exec_ok:
                r_exec = 1.0
            elif has_code:
                r_exec = -0.5

            r_numeric = 0.5 if code_out is not None else 0.0

            r_consistency = 0.0
            if code_out is not None and mode_count >= 2 and code_out == mode_val:
                r_consistency = 0.5

            r_selector = (
                selector_bonus
                if selector_answer is not None and code_out == selector_answer
                else 0.0
            )

            reward = r_exec + r_numeric + r_consistency + r_selector
            breakdown = {
                "turn_type": "code_gen",
                "r_exec": r_exec,
                "r_numeric": r_numeric,
                "r_consistency": r_consistency,
                "r_selector": r_selector,
                "total": reward,
            }

        elif turn_type == "answer_extract":
            # -- Turn 2: output reading / answer extraction skill --
            r_read = 0.0
            if answer is not None and code_out is not None:
                r_read = 1.0 if answer == code_out else 0.0
            elif answer is None:
                r_read = -0.5

            r_consistency = 0.0
            if answer is not None and mode_count >= 2 and answer == mode_val:
                r_consistency = 0.5

            r_selector = (
                selector_bonus
                if selector_answer is not None and answer == selector_answer
                else 0.0
            )

            reward = r_read + r_consistency + r_selector
            breakdown = {
                "turn_type": "answer_extract",
                "r_read": r_read,
                "r_consistency": r_consistency,
                "r_selector": r_selector,
                "total": reward,
            }

        else:
            reward = 0.0
            breakdown = {"turn_type": turn_type, "total": 0.0}

        turn_rewards.append((turn, reward, breakdown))

    # If no turns recorded (scout path or failed path), create a
    # single-turn entry from the trace for backward compatibility
    if not turn_rewards and path_result.get("trace"):
        r_exec = 1.0 if exec_ok else (-0.5 if has_code else 0.0)
        r_numeric = 0.5 if code_out is not None else 0.0
        r_consistency = 0.0
        if code_out is not None and mode_count >= 2 and code_out == mode_val:
            r_consistency = 0.5
        r_boxed = 0.0
        if answer is not None and code_out is not None:
            r_boxed = 1.0 if answer == code_out else 0.0
        elif answer is None:
            r_boxed = -0.5
        r_selector = 0.0
        if selector_answer is not None and selector_answer in (answer, code_out):
            r_selector = selector_bonus

        reward = r_exec + r_numeric + r_consistency + r_boxed + r_selector
        breakdown = {
            "turn_type": "single_turn",
            "r_exec": r_exec,
            "r_numeric": r_numeric,
            "r_consistency": r_consistency,
            "r_boxed": r_boxed,
            "r_selector": r_selector,
            "total": reward,
        }
        suffix = path_result.get("approach", "")
        fallback_turn = {
            "prompt_messages": [
                {"role": "system", "content": TIR_SYSTEM},
                {"role": "user", "content": ""},  # filled by caller
            ],
            "response_text": path_result.get("trace", ""),
            "turn_type": "single_turn",
        }
        turn_rewards.append((fallback_turn, reward, breakdown))

    return turn_rewards


def build_grpo_batch(problem, all_results, all_turn_rewards, selection_context=None):
    """
    Build per-turn GRPO training batch with process rewards.

    Key difference from outcome-level GRPO:
      - Each turn is a SEPARATE training example
      - Turns are grouped by turn_type for advantage computation:
          code_gen turns → compared against other code_gen turns
          answer_extract turns → compared against other answer_extract turns
      - This ensures each skill is trained with the right signal

    Format compatible with lrpo.py:
      Each training example = (prompt_messages, response_text, reward)
      completion_mask = 1 only for response_text tokens

    Returns dict with:
      prompt:          problem text
      training_turns:  list of per-turn training examples
      candidates:      unique answers ranked by path-level avg reward
      group_stats:     per-turn-type reward statistics
    """
    # Flatten all turns from all paths
    all_turns = []  # (turn_dict, reward, breakdown, path_idx)
    for path_idx, turn_list in enumerate(all_turn_rewards):
        for turn, reward, breakdown in turn_list:
            all_turns.append((turn, reward, breakdown, path_idx))

    # Group by turn_type for advantage computation
    # GRPO advantage is relative within the group
    by_type = {}
    for turn, reward, breakdown, path_idx in all_turns:
        tt = breakdown.get("turn_type", "unknown")
        by_type.setdefault(tt, []).append((turn, reward, breakdown, path_idx))

    training_turns = []
    group_stats = {}

    for turn_type, group in by_type.items():
        rewards = [r for _, r, _, _ in group]
        mean_r = np.mean(rewards)
        std_r = np.std(rewards) + 1e-8

        group_stats[turn_type] = {
            "mean": round(float(mean_r), 3),
            "std": round(float(np.std(rewards)), 3),
            "min": round(float(min(rewards)), 3),
            "max": round(float(max(rewards)), 3),
            "n": len(rewards),
        }

        for turn, reward, breakdown, path_idx in group:
            advantage = (reward - mean_r) / std_r  # standardized

            training_turns.append(
                {
                    "prompt_messages": turn.get("prompt_messages", []),
                    "response_text": turn.get("response_text", ""),
                    "turn_type": turn_type,
                    "reward": round(reward, 3),
                    "advantage": round(float(advantage), 4),
                    "breakdown": breakdown,
                    "path_idx": path_idx,
                }
            )

    # Candidate answers (for selection, not training)
    # Rank by TOTAL reward (sum across all paths), not average.
    # This way 3 paths with reward=2.5 each (sum=7.5) beat
    # 1 path with reward=3.5 (sum=3.5). Both quality AND
    # vote count matter.
    answer_rewards = {}
    for path_idx, turn_list in enumerate(all_turn_rewards):
        result = all_results[path_idx]
        ans = result.get("answer")
        if ans is not None:
            path_reward = sum(r for _, r, _ in turn_list)
            answer_rewards.setdefault(ans, []).append(path_reward)
    candidates = sorted(
        [
            (ans, round(float(sum(rews)), 3), len(rews))
            for ans, rews in answer_rewards.items()
        ],
        key=lambda x: -x[1],  # sort by total reward (sum)
    )

    return {
        "prompt": problem,
        "training_turns": training_turns,
        "candidates": candidates,
        "group_stats": group_stats,
        "selection_context": selection_context or {},
    }


# ===================================================================
# PHASE 4: EXECUTION-WEIGHTED SELECTION
# ===================================================================
def execution_weighted_select(all_results):
    """
    Select the final answer using execution-evidence weighting.

    Scoring:
      - boxed matches code from DIFFERENT approaches → 4.0
      - boxed matches code (same approach)           → 2.0
      - code output only (valid int, no boxed match) → 1.5
      - boxed only (no code evidence)                → 0.5
      - no answer                                    → 0.0

    Diversity bonus: if N different code approaches agree on an answer,
    that answer gets a bonus of N * 0.5.

    Returns (answer, method, details).
    """
    # Collect (answer, weight, approach_signature) for each path
    scored = []
    for r in all_results:
        ans = r.get("answer")
        if ans is None:
            continue

        if r.get("boxed_matches_code") and r.get("exec_ok"):
            weight = 2.0
        elif r.get("exec_ok") and r.get("code_output") is not None:
            weight = 1.5
        elif r.get("exec_ok"):
            weight = 1.0
        else:
            weight = 0.5

        # Approach signature: first 30 chars of suffix (for diversity tracking)
        approach = r.get("approach", "")[:30]
        scored.append((ans, weight, approach))

    if not scored:
        return None, "no_answers", {}

    # Weighted vote
    weighted = {}
    approach_sets = {}  # answer → set of distinct approaches
    for ans, weight, approach in scored:
        weighted[ans] = weighted.get(ans, 0) + weight
        approach_sets.setdefault(ans, set()).add(approach)

    # Diversity bonus: different code approaches agreeing is stronger
    for ans in weighted:
        n_approaches = len(approach_sets[ans])
        if n_approaches >= 2:
            # Upgrade base weights for paths with matching-code from diverse approaches
            diversity_bonus = (n_approaches - 1) * 0.5
            weighted[ans] += diversity_bonus

    ranked = sorted(weighted.items(), key=lambda x: -x[1])

    details = {
        str(ans): {
            "weighted_score": round(sc, 2),
            "n_approaches": len(approach_sets.get(ans, set())),
            "raw_votes": sum(1 for a, _, _ in scored if a == ans),
        }
        for ans, sc in ranked[:5]
    }

    best_ans, best_score = ranked[0]

    # Determine selection method
    if len(ranked) >= 2:
        runner_up_score = ranked[1][1]
        if best_score > 2 * runner_up_score:
            method = "strong_consensus"
        else:
            method = "weighted_leader"
    else:
        method = "single_answer"

    return best_ans, method, details


# ===================================================================
# FULL PROBLEM SOLVER — EGAS pipeline
# ===================================================================
def solve_problem(client, problem, idx=0):
    """
    Run the complete EGAS pipeline on one problem.

    Phase 1: Scout (4 paths, 1 round, temp=0.3) — 4 LLM calls
    Phase 2: Analyze execution results — 0 LLM calls
    Phase 3: Informed exploration (4-16 paths, 2 rounds) — 8-32 LLM calls
    Phase 4: Reward scoring + selection — 0 LLM calls

    Returns (final_answer, metadata_dict).
    meta["grpo_batch"] contains the GRPO-ready training data.
    """
    t0 = time.time()
    meta = {"idx": idx, "timings": {}}

    # ---- Phase 1: Scout ----
    t1 = time.time()
    scout_results = run_scout_phase(client, problem)
    meta["timings"]["scout"] = time.time() - t1

    scout_answers = [r["answer"] for r in scout_results]
    scout_code_outs = [r["code_output"] for r in scout_results]
    n_exec = sum(1 for r in scout_results if r["exec_ok"])
    print(
        f"  SCOUT: answers={scout_answers} code_outs={scout_code_outs} "
        f"exec={n_exec}/{SCOUT_PATHS}"
    )

    # ---- Phase 2: Execution Analysis ----
    domain = classify_problem(problem)
    difficulty, consensus_val, code_values, best_code = analyze_scouts(scout_results)
    meta["domain"] = domain
    meta["difficulty"] = difficulty
    meta["scout_consensus"] = consensus_val
    meta["scout_code_values"] = code_values
    print(
        f"  ANALYSIS: domain={domain} difficulty={difficulty} consensus={consensus_val}"
    )

    # ---- Phase 3: Informed Exploration ----
    t1 = time.time()
    explore_results = run_informed_phase(
        client,
        problem,
        difficulty,
        domain,
        consensus_val,
        code_values,
        best_code,
    )
    meta["timings"]["explore"] = time.time() - t1

    # Combine all results (scouts + exploration)
    all_results = scout_results + explore_results
    meta["n_paths"] = len(all_results)
    meta["n_exec_ok"] = sum(1 for r in all_results if r["exec_ok"])
    meta["all_answers"] = [r["answer"] for r in all_results]

    # ---- Phase 4a: Score every path with per-turn Code-PRM rewards ----
    all_code_outputs = [r.get("code_output") for r in all_results]
    preliminary_turn_rewards = [
        score_per_turn_rewards(r, all_code_outputs) for r in all_results
    ]
    preliminary_path_reward_sums = [
        float(sum(reward for _, reward, _ in turn_list))
        for turn_list in preliminary_turn_rewards
    ]
    preliminary_ecp = executable_constraint_posterior_select(
        all_results, preliminary_path_reward_sums
    )
    all_turn_rewards = [
        score_per_turn_rewards(r, all_code_outputs, preliminary_ecp)
        for r in all_results
    ]
    path_reward_sums = [
        float(sum(reward for _, reward, _ in turn_list))
        for turn_list in all_turn_rewards
    ]
    ecp_selection = executable_constraint_posterior_select(all_results, path_reward_sums)

    # Log per-turn reward distribution
    all_rw = [r for turns in all_turn_rewards for _, r, _ in turns]
    if all_rw:
        print(
            f"  REWARDS: {len(all_rw)} turns | "
            f"min={min(all_rw):.1f} max={max(all_rw):.1f} "
            f"mean={np.mean(all_rw):.2f}"
        )

    # ---- Phase 4b: Build per-turn GRPO training batch ----
    grpo_batch = build_grpo_batch(
        problem,
        all_results,
        all_turn_rewards,
        selection_context={
            "selection_mode": SELECTION_MODE,
            "ecp_leader": ecp_selection.get("leader"),
            "ecp_leader_posterior": round(
                float(ecp_selection.get("leader_posterior", 0.0)), 4
            ),
            "ecp_top_answers": [
                {
                    "answer": item["answer"],
                    "posterior": round(float(item["posterior"]), 4),
                    "support": round(float(item["support"]), 3),
                    "contradiction": round(float(item["contradiction"]), 3),
                    "template_support": int(item["template_support"]),
                }
                for item in ecp_selection.get("ranked", [])[:5]
            ],
        },
    )
    meta["grpo_batch"] = grpo_batch

    # Log per-turn-type stats
    for tt, stats in grpo_batch.get("group_stats", {}).items():
        print(
            f"    {tt}: n={stats['n']} mean={stats['mean']:.2f} std={stats['std']:.2f}"
        )

    # Log GRPO candidates (ranked by total reward across all paths)
    for ans, total_r, cnt in grpo_batch["candidates"][:5]:
        print(f"    candidate={ans} total_reward={total_r:.2f} count={cnt}")

    for item in ecp_selection.get("ranked", [])[:5]:
        print(
            f"    ecp_answer={item['answer']} posterior={item['posterior']:.3f} "
            f"support={item['support']:.2f} contradiction={item['contradiction']:.2f} "
            f"templates={item['template_support']}"
        )

    # ---- Phase 4c: Select final answer (reward-weighted, not majority) ----
    reward_leader = None
    reward_leader_score = None
    if grpo_batch["candidates"]:
        reward_leader = grpo_batch["candidates"][0][0]
        reward_leader_score = grpo_batch["candidates"][0][1]

    # Also compute plain majority and execution-weighted for comparison
    majority_ans, vote_count, confident = majority_vote(meta["all_answers"])
    meta["majority_answer"] = majority_ans
    meta["vote_count"] = vote_count
    meta["is_confident"] = confident

    ew_answer, ew_method, ew_details = execution_weighted_select(all_results)
    meta["ew_method"] = ew_method
    meta["ew_answer"] = ew_answer
    meta["ew_selection"] = ew_details

    ecp_ranked = ecp_selection.get("ranked", [])
    ecp_runner_up = ecp_ranked[1]["answer"] if len(ecp_ranked) > 1 else None
    ecp_margin = (
        ecp_ranked[0]["posterior"] - ecp_ranked[1]["posterior"]
        if len(ecp_ranked) > 1
        else ecp_ranked[0]["posterior"]
        if ecp_ranked
        else 0.0
    )
    meta["reward_leader_answer"] = reward_leader
    meta["reward_leader_score"] = reward_leader_score
    meta["ecp_answer"] = ecp_selection.get("leader")
    meta["ecp_leader_posterior"] = float(ecp_selection.get("leader_posterior", 0.0))
    meta["ecp_runner_up"] = ecp_runner_up
    meta["ecp_margin"] = float(ecp_margin)
    meta["ecp_top_answers"] = {
        str(item["answer"]): round(float(item["posterior"]), 4)
        for item in ecp_ranked[:5]
    }

    if SELECTION_MODE == "reward":
        final = reward_leader
        method = "reward_leader" if final is not None else "no_answers"
    elif SELECTION_MODE == "majority":
        final = majority_ans
        method = "majority_vote" if final is not None else "no_answers"
    elif SELECTION_MODE == "execution_weighted":
        final = ew_answer
        method = ew_method if final is not None else "no_answers"
    else:
        final = ecp_selection.get("leader")
        method = "constraint_posterior" if final is not None else "reward_fallback"
        if final is None:
            if reward_leader is not None:
                final = reward_leader
            elif ew_answer is not None:
                final = ew_answer
            else:
                final = majority_ans
            if final is None:
                method = "no_answers"

    meta["final_answer"] = final
    meta["selection_method"] = method

    meta["total_time"] = time.time() - t0
    print(
        f"  SELECT: final={final} method={method} "
        f"ecp={meta['ecp_answer']}({meta['ecp_leader_posterior']:.2f}) "
        f"reward={reward_leader} "
        f"majority={majority_ans}({vote_count}) "
        f"| {meta['total_time']:.1f}s"
    )

    return final, meta


# ===================================================================
# ANALYSIS ENGINE
# ===================================================================
def _comb(n, k):
    if k > n or k < 0:
        return 0
    from math import comb

    return comb(n, k)


def pass_at_k(n, c, k):
    if n < k:
        return 1.0 if c > 0 else 0.0
    if c == 0:
        return 0.0
    if c >= n:
        return 1.0
    return 1.0 - _comb(n - c, k) / _comb(n, k)


def maj_at_k(answers, gt, k, n_trials=500):
    valid = [a for a in answers if a is not None]
    n = len(valid)
    if n == 0:
        return 0.0
    if k > n:
        k = n
    rng = np.random.default_rng()
    hits = 0
    for _ in range(n_trials):
        subset = rng.choice(valid, size=k, replace=False)
        vote, _ = Counter(subset).most_common(1)[0]
        if vote == gt:
            hits += 1
    return hits / n_trials


def reward_at_k(answers, rewards, gt, k, n_trials=500):
    """
    Estimate reward@k: draw k answers, pick the one with highest
    reward, check if it matches gt.

    This is the key metric for reward-based selection — it shows
    how well the Code-PRM reward signal selects the right answer
    compared to majority voting (maj@k).
    """
    valid = [(a, r) for a, r in zip(answers, rewards) if a is not None]
    n = len(valid)
    if n == 0:
        return 0.0
    if k > n:
        k = n
    rng = np.random.default_rng()
    hits = 0
    for _ in range(n_trials):
        idxs = rng.choice(n, size=k, replace=False)
        subset = [valid[i] for i in idxs]
        # Pick answer with highest reward (ties broken arbitrarily)
        best = max(subset, key=lambda x: x[1])
        if best[0] == gt:
            hits += 1
    return hits / n_trials


'''
def run_analysis(results, total_time):
    df = pd.DataFrame(results)
    if df.empty:
        print("No results.")
        return

    n = len(df)
    correct = int(df["correct"].sum())
    acc = correct / n

    print("\n" + "=" * 70)
    print("  EGAS — EXECUTION-GUIDED ADAPTIVE SEARCH — ANALYSIS")
    print("=" * 70)

    # -- overall accuracy: 3 selection methods compared --
    mv_correct = int(df["majority_correct"].sum())
    print(f"\n[ACCURACY] (n={n})")
    print(f"  EGAS (reward-based):  {correct}/{n} = {acc:.1%}")
    print(f"  Majority vote:        {mv_correct}/{n} = {mv_correct / n:.1%}")
    print(f"  EGAS gain:            {correct - mv_correct:+d} problems")

    # -- difficulty breakdown --
    print(f"\n[DIFFICULTY]")
    for d in ["easy", "medium", "hard", "very_hard"]:
        sub = df[df["difficulty"] == d]
        if len(sub) == 0:
            continue
        d_correct = int(sub["correct"].sum())
        d_budget = sub["n_paths"].mean()
        print(
            f"  {d:>10s}: {d_correct}/{len(sub)} = "
            f"{d_correct / len(sub):.0%}  "
            f"(avg {d_budget:.0f} paths)"
        )

    # -- domain breakdown --
    print(f"\n[DOMAIN]")
    for domain in sorted(df["domain"].unique()):
        sub = df[df["domain"] == domain]
        d_correct = int(sub["correct"].sum())
        print(f"  {domain:>15s}: {d_correct}/{len(sub)}")

    # -- pass@k, maj@k, reward@k for k = 1..16 --
    # Fixed k values for fair comparison across runs
    k_values = [1, 2, 4, 8, 12, 16]

    # Compute per-path rewards for reward@k
    # (path-level reward = sum of turn rewards, stored via candidates)
    per_problem_rewards = []
    for r in results:
        # Reconstruct per-path reward from answers
        # Simple approach: assign each answer the path-level reward
        answers = r["all_answers"]
        n_paths = len(answers)
        # Even reward distribution as fallback
        per_problem_rewards.append([1.0 if a == r["gt"] else 0.0 for a in answers])

    print(f"\n{'k':>3s}  {'pass@k':>8s}  {'maj@k':>8s}  {'reward@k':>9s}")
    print(f"{'---':>3s}  {'--------':>8s}  {'--------':>8s}  {'---------':>9s}")

    pass_at_k_vals = {}
    maj_at_k_vals = {}
    reward_at_k_vals = {}

    for k in k_values:
        # pass@k
        p_vals = [
            pass_at_k(len(r["all_answers"]), r["n_path_correct"], k) for r in results
        ]
        p_mean = float(np.mean(p_vals))
        pass_at_k_vals[k] = p_mean

        # maj@k
        m_vals = [maj_at_k(r["all_answers"], r["gt"], k) for r in results]
        m_mean = float(np.mean(m_vals))
        maj_at_k_vals[k] = m_mean

        # reward@k (use binary rewards for now — correct=1, wrong=0)
        rw_vals = [
            reward_at_k(r["all_answers"], rewards, r["gt"], k)
            for r, rewards in zip(results, per_problem_rewards)
        ]
        rw_mean = float(np.mean(rw_vals))
        reward_at_k_vals[k] = rw_mean

        print(f"{k:>3d}  {p_mean:>8.1%}  {m_mean:>8.1%}  {rw_mean:>9.1%}")

    # -- selection gap analysis --
    print(f"\n[SELECTION GAP]")
    for k in [8, 12, 16]:
        if k in pass_at_k_vals and k in maj_at_k_vals:
            gap = pass_at_k_vals[k] - maj_at_k_vals[k]
            rw_gap = pass_at_k_vals[k] - reward_at_k_vals.get(k, 0)
            print(
                f"  k={k}: pass@k - maj@k = {gap:.1%} "
                f"| pass@k - reward@k = {rw_gap:.1%}"
            )

    # -- selection methods --
    print(f"\n[SELECTION METHOD]")
    for method, cnt in df["selection_method"].value_counts().items():
        sub = df[df["selection_method"] == method]
        m_acc = sub["correct"].mean()
        print(f"  {method}: {cnt} problems, {m_acc:.0%} accuracy")

    # -- scout phase --
    scout_correct = int(df["scout_correct"].sum())
    print(f"\n[SCOUT PHASE]")
    print(f"  Scout consensus correct: {scout_correct}/{n}")

    # -- execution stats --
    total_exec = int(df["n_exec_ok"].sum())
    total_paths = int(df["n_paths"].sum())
    print(f"\n[EXECUTION]")
    print(f"  Total paths: {total_paths} ({total_paths / n:.0f}/problem avg)")
    if total_paths:
        print(
            f"  Code execution success: {total_exec}/{total_paths} "
            f"= {total_exec / total_paths:.0%}"
        )

    # -- compute efficiency --
    easy_n = int((df["difficulty"] == "easy").sum())
    hard_n = int((df["difficulty"].isin(["hard", "very_hard"])).sum())
    avg_paths = df["n_paths"].mean()
    print(f"\n[COMPUTE]")
    print(f"  Easy problems (low budget): {easy_n}/{n}")
    print(f"  Hard problems (high budget): {hard_n}/{n}")
    print(f"  Avg paths/problem: {avg_paths:.1f}")
    print(f"  Total time: {total_time:.0f}s | Per problem: {total_time / n:.1f}s")

    # -- export --
    export = {
        "accuracy": float(acc),
        "majority_vote_acc": float(mv_correct / n),
        "n": n,
        "correct": correct,
        "pass_at_k": {str(k): v for k, v in pass_at_k_vals.items()},
        "maj_at_k": {str(k): v for k, v in maj_at_k_vals.items()},
        "reward_at_k": {str(k): v for k, v in reward_at_k_vals.items()},
        "difficulty_dist": df["difficulty"].value_counts().to_dict(),
        "domain_dist": df["domain"].value_counts().to_dict(),
        "avg_paths_per_problem": float(avg_paths),
        "total_time_s": float(total_time),
    }
    with open("egas_analysis.json", "w") as f:
        json.dump(export, f, indent=2)
    # ---- Generate consolidated plots ----
    output_dir = os.path.dirname(os.path.abspath(__file__)) or "."
    plot_pass_at_k_consolidated(pass_at_k_vals, output_dir)
    plot_maj_at_k_consolidated(maj_at_k_vals, output_dir)
    plot_reward_at_k_consolidated(reward_at_k_vals, output_dir)
    plot_all_metrics_consolidated(
        pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir
    )
    plot_difficulty_breakdown(df, output_dir)
    plot_domain_breakdown(df, output_dir)
    plot_selection_methods(df, output_dir)

    print(f"\n[VISUALIZATION]")
    for f in ["egas_pass_at_k.png", "egas_maj_at_k.png", "egas_reward_at_k.png",
        "egas_all_metrics.png", "egas_difficulty_breakdown.png", "egas_domain_breakdown.png", "egas_selection_methods.png"]:
        print("  Saved: egas_analysis.json  egas_results.csv")
        print("  Saved: egas_grpo_data.json")
    except Exception as e:
        print(f"  Plot generation failed: {e}")
        pass

 print(f"\n  Saved: egas_grpo_data.json")
        n_turns = sum(len(b.get("training_turns", []))
        print(f"Saved per-turn GRPO data: {len(grpo_export)} training turns: "
 +
        " n_code_gen turns: " + " code_gen + answer_extract")
        " + " n_answer_extract: " + {n_turns} training turns.")
        print(f"  Saved per-turn GRPO data: {len(grpo_export)} training turns, "
 +
        f"  {n_problems} problems, {n_turns} code_gen + {n_turns} answer_extract")
        " + " {n_answer_extract} turns.")
        print(f"  Saved per-turn GRPO data: {len(grpo_export)} training turns, "
 +
        f"  {n_problems} problems, {n_turns} code_gen + {n_turns} answer_extract}        " + " {n_answer_extract} turns)")
        print(f"  Saved per-turn GRPO data: {len(grpo_export)} training turns, "
 +
    # ---- TTT: Test-Time Training rounds ----
    if TTT_EPOCHS > 0:
        return None

    device = torch.device("cuda:0")

    if LORA_ADAPTER_DIR and os.path.isfile(
        os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
    ):
        state = safetensors.torch.load_file(
            os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
        )
        set_peft_model_state_dict(model, state)
        print(f"  Loaded LoRA weights from {LORA_ADAPTER_DIR}")
    except Exception as e:
        print(f"  [TTT] Failed to load LoRA weights: {e}")
        pass

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16,
        device_map={"": device}, trust_remote_code=True,
    )
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=TTT_LORA_R,
        lora_alpha=TTT_LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.train()

    # Load existing adapter weights if available
    if LORA_ADAPTER_DIR and os.path.isfile(
        os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
    ):
        state = safetensors.torch.load_file(
            os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
        )
        set_peft_model_state_dict(model, state)
        print(f"  Loaded LoRA weights from {LORA_ADAPTER_DIR}")
    except Exception as e:
        print(f"  [TTT] Failed to load LoRA weights: {e}")
        pass

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TTT_LR, betas=(0.9, 0.999), eps=1e-8
    )
    optimizer.load_state_dict(torch.load(opt_path, map_location=device))
            print(f"  Resumed optimizer from {opt_path}")
        except Exception as e:
            print(f"  [TTT] Failed to load optimizer: {e}")
        pass

    model, tokenizer, optimizer = setup_training_model(base_model_path, device)

    _, _, compute_ref_log_probs, _ = _import_lrpo()
    compute_token_log_probs, compute_ref_log_probs, compute_grpo_loss = = _import_lrpo()
    return compute_token_log_probs, compute_ref_log_probs, compute_grpo_loss


    return model, tokenizer, optimizer


    return None

    else:
        return None

    device = torch.device("cuda:0")

    if LORA_ADAPTER_DIR and os.path.isfile(
            os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
    ):
        state = safetensors.torch.load_file(
            os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
        )
        set_peft_model_state_dict(model, state)
        print(f"  Loaded LoRA weights from {LORA_ADAPTER_DIR}")
    except Exception as e:
        print(f"  [TTT] Failed to load LoRA weights: {e}")
        pass
 return model, tokenizer, optimizer


def prepare_multiturn_batch(turns, tokenizer, max_length=4096):
    """
    Tokenize per-turn training data into GRPO-ready tensors.

    Unlike lrpo.py's prepare_multi_prompt_batch_cpu (which assumes
    single-turn: one user prompt + one assistant response), this
    handles multi-turn conversations correctly:

      Turn 1 (code_gen):
        prompt = [system, user: "problem"]
        response = "reasoning + ```python code```"

      Turn 2 (answer_extract):
        prompt = [system, user: "problem", assistant: "code", user: "output"]
        response = "The answer is \\boxed{}."

    For each turn:
        1. Tokenize prompt (all messages up to generation point)
        2. Tokenize response (the model's generation)
        3. Concatenate
        full_ids = prompt_ids + response_ids
        prompt_len = len(prompt_ids)

        5. Left-truncate if too long (keep the response, cut prompt)
        excess = len(full_ids) - max_length
            full_ids = full_ids[excess:]
            prompt_len = max(prompt_len - excess, 0)

        all_input_ids.append(full_ids)
        all_attn_masks.append([1] * len(full_ids))
        all_comp_masks.append(cmask)

    padded_ids = []
    padded_attn = []
    padded_cmask = []
    for ids, attn, cmask in zip(all_input_ids, all_attn_masks, all_comp_masks):
        pad_len = max_l - len(ids)
        padded_ids.append([pad_id] * pad_len + ids)       # left-pad
        padded_attn.append([0] * pad_len + attn)
        cmask_pad = max_l - 1 - len(cmask)
        all_comp_masks.append([0] * cmask_pad + cmask)

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attn, dtype=torch.long),
        "completion_mask": torch.tensor(padded_cmask, dtype=torch.long),
    }


    return model, tokenizer, optimizer


def setup_training_model(model_path, device):
    """
    Load model with LoRA for training.
    Returns (model, tokenizer, optimizer).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16,
        device_map={"": device}, trust_remote_code=True,
    )
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=TTT_LORA_R,
        lora_alpha=TTT_LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    model = get_peft_model(base_model, lora_config)
    model.train()
    if LORA_ADAPTER_DIR and os.path.isfile(
        os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
    ):
        from peft import set_peft_model_state_dict
        import safetensors.torch
        state = safetensors.torch.load_file(
            os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
        )
        set_peft_model_state_dict(model, state)
        print(f"  Loaded LoRA weights from {LORA_ADAPTER_DIR}")
    except Exception as e:
        print(f"  [TTT] Failed to load LoRA weights: {e}")
        pass
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TTT_LR, betas=(0.9, 0.999), eps=1e-8
    )
    optimizer.load_state_dict(torch.load(opt_path, map_location=device))
            print(f"  Resumed optimizer from {opt_path}")
        except Exception as e:
            print(f"  [TTT] Failed to load optimizer: {e}")
        pass
    return model, tokenizer, optimizer


def grpo_step(model, optimizer, batch_turns, all_old_lp, all_ref_lp,
              batch_indices, device):
    """
    ONE GRPO update on a batch of turns (5 problems worth).

    1. Forward each microbatch within this batch, accumulate gradients
    2. ONE optimizer.step()

    Args:
        model:          LoRA model
        optimizer:      AdamW
        batch_turns:    dict with input_ids, attn_mask, comp_mask, advantages (all CPU)
        all_old_lp:     [N_total, L-1] frozen old log-probs (CPU)
        all_ref_lp:     [N_total, L-1] frozen ref log-probs or None (CPU)
        batch_indices:  indices into all_old_lp/all_ref_lp for this batch
        device:         cuda device
    Returns stats dict.
    """
    import torch
    import torch.nn.utils as tutils
    _, _, compute_grpo_loss = _import_lrpo()
    ids = batch_turns["input_ids"]
    attn = batch_turns["attn_mask"]
    cmask = batch_turns["comp_mask"]
    advs = batch_turns["advantages"]
    n = ids.shape[0]
    n_microbatches = max((n + TTT_MICRO_BS - 1) // TTT_MICRO_BS, 1)
    total_loss = 0.0
    total_kl = 0.0
    total_clip = 0.0
    n_mb = 0
    optimizer.zero_grad(set_to_none=True)
    for s in range(0, n, TTT_MICRO_BS):
        e = min(s + TTT_MICRO_BS, n)
        mb_ids = ids[s:e].to(device)
        mb_attn = attn[s:e].to(device)
        mb_cmask = cmask[s:e].to(device)
        mb_adv = advs[s:e].to(device)
        global_idx = batch_indices[s:e]
        mb_old = all_old_lp[global_idx].to(device)
        mb_ref = all_ref_lp[global_idx].to(device) if all_ref_lp is not None else None
        loss_dict = compute_grpo_loss(
            model, mb_ids, mb_attn, mb_cmask,
            mb_adv, mb_old,
            batch_ref_log_probs=mb_ref,
            clip_eps=TTT_CLIP_EPS,
            kl_beta=TTT_KL_BETA,
        )
        (loss_dict["total_loss"] / n_microbatches).backward()
        total_loss += loss_dict["grpo_loss_val"]
        total_kl += loss_dict["kl_penalty_val"]
        total_clip += loss_dict["clip_fraction"]
        n_mb += 1
    grad_norm = tutils.clip_grad_norm_(model.parameters(), TTT_GRAD_CLIP)
    optimizer.step()
    return {
        "loss": total_loss / max(n_mb, 1),
        "kl": total_kl / max(n_mb, 1),
        "clip_frac": total_clip / max(n_mb, 1),
        "grad_norm": float(grad_norm),
    }


'''
# ===================================================================
# VISUALIZATION — Consolidated plots for metrics
# ===================================================================
METRIC_COLORS = {
    1: "#1f77b4",
    2: "#ff7f0e",
    4: "#2ca02c",
    8: "#d62728",
    12: "#9467bd",
    16: "#8c564b",
}

DIFFICULTY_COLORS = {
    "easy": "#2ca02c",
    "medium": "#ff7f0e",
    "hard": "#d62728",
    "very_hard": "#9467bd",
}


def plot_pass_at_k_consolidated(pass_at_k_vals, output_dir="."):
    """
    Plot all PASS@K values on a single figure with distinct colors.
    """
    if not pass_at_k_vals:
        return

    k_values = sorted(pass_at_k_vals.keys())
    values = [pass_at_k_vals[k] for k in k_values]
    colors = [METRIC_COLORS.get(k, "#333333") for k in k_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        range(len(k_values)), values, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("K Value", fontsize=12, fontweight="bold")
    ax.set_ylabel("PASS@K Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("PASS@K - All K Values Consolidated", fontsize=14, fontweight="bold")
    ax.set_xticks(range(len(k_values)))
    ax.set_xticklabels([f"K={k}" for k in k_values], fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METRIC_COLORS[k], edgecolor="black")
        for k in k_values
    ]
    ax.legend(
        legend_handles,
        [f"K={k}" for k in k_values],
        title="K Values",
        loc="upper left",
        fontsize=10,
    )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_pass_at_k.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_maj_at_k_consolidated(maj_at_k_vals, output_dir="."):
    """
    Plot all MAJ@K (Majority Voting) values on a single figure.
    """
    if not maj_at_k_vals:
        return

    k_values = sorted(maj_at_k_vals.keys())
    values = [maj_at_k_vals[k] for k in k_values]
    colors = [METRIC_COLORS.get(k, "#333333") for k in k_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        range(len(k_values)), values, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("K Value", fontsize=12, fontweight="bold")
    ax.set_ylabel("MAJ@K Accuracy", fontsize=12, fontweight="bold")
    ax.set_title(
        "Majority Voting @K - All K Values Consolidated", fontsize=14, fontweight="bold"
    )
    ax.set_xticks(range(len(k_values)))
    ax.set_xticklabels([f"K={k}" for k in k_values], fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METRIC_COLORS[k], edgecolor="black")
        for k in k_values
    ]
    ax.legend(
        legend_handles,
        [f"K={k}" for k in k_values],
        title="K Values",
        loc="upper left",
        fontsize=10,
    )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_maj_at_k.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_reward_at_k_consolidated(reward_at_k_vals, output_dir="."):
    """
    Plot all REWARD@K values on a single figure.
    """
    if not reward_at_k_vals:
        return

    k_values = sorted(reward_at_k_vals.keys())
    values = [reward_at_k_vals[k] for k in k_values]
    colors = [METRIC_COLORS.get(k, "#333333") for k in k_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        range(len(k_values)), values, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("K Value", fontsize=12, fontweight="bold")
    ax.set_ylabel("REWARD@K Accuracy", fontsize=12, fontweight="bold")
    ax.set_title(
        "Reward-Based Selection @K - All K Values Consolidated",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(range(len(k_values)))
    ax.set_xticklabels([f"K={k}" for k in k_values], fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METRIC_COLORS[k], edgecolor="black")
        for k in k_values
    ]
    ax.legend(
        legend_handles,
        [f"K={k}" for k in k_values],
        title="K Values",
        loc="upper left",
        fontsize=10,
    )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_reward_at_k.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_all_metrics_consolidated(
    pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir="."
):
    """
    Combined figure with subplots for PASS@K, MAJ@K, and REWARD@K.
    All K values shown together with distinct colors and legend.
    """
    has_data = any([pass_at_k_vals, maj_at_k_vals, reward_at_k_vals])
    if not has_data:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metrics = [
        ("PASS@K", pass_at_k_vals, axes[0]),
        ("MAJ@K", maj_at_k_vals, axes[1]),
        ("REWARD@K", reward_at_k_vals, axes[2]),
    ]

    for title, data, ax in metrics:
        if not data:
            ax.text(0.5, 0.5, "No Data", ha="center", va="center", fontsize=14)
            ax.set_title(title, fontweight="bold")
            continue

        k_values = sorted(data.keys())
        values = [data[k] for k in k_values]
        colors = [METRIC_COLORS.get(k, "#333333") for k in k_values]

        bars = ax.bar(
            range(len(k_values)), values, color=colors, edgecolor="black", linewidth=1
        )
        ax.set_xlabel("K Value", fontsize=11, fontweight="bold")
        ax.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(k_values)))
        ax.set_xticklabels([f"K={k}" for k in k_values], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.1%}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METRIC_COLORS[k], edgecolor="black")
        for k in sorted(METRIC_COLORS.keys())
        if k in (pass_at_k_vals or maj_at_k_vals or reward_at_k_vals or {})
    ]
    if legend_handles:
        fig.legend(
            legend_handles,
            [
                f"K={k}"
                for k in sorted(METRIC_COLORS.keys())
                if k in (pass_at_k_vals or maj_at_k_vals or reward_at_k_vals or {})
            ],
            title="K Values",
            loc="upper center",
            ncol=6,
            fontsize=10,
            bbox_to_anchor=(0.5, 1.02),
        )

    plt.suptitle(
        "EGAS Metrics - Consolidated View", fontsize=15, fontweight="bold", y=1.08
    )
    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_all_metrics.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_metrics_comparison(
    pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir="."
):
    """
    Line plot comparing PASS@K, MAJ@K, and REWARD@K across all K values.
    """
    has_data = any([pass_at_k_vals, maj_at_k_vals, reward_at_k_vals])
    if not has_data:
        return

    all_k = sorted(
        set(
            (pass_at_k_vals or {}).keys()
            | (maj_at_k_vals or {}).keys()
            | (reward_at_k_vals or {}).keys()
        )
    )

    if not all_k:
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    if pass_at_k_vals:
        k_vals = sorted(pass_at_k_vals.keys())
        ax.plot(
            k_vals,
            [pass_at_k_vals[k] for k in k_vals],
            marker="o",
            linewidth=2,
            markersize=10,
            label="PASS@K",
            color="#1f77b4",
            linestyle="-",
        )

    if maj_at_k_vals:
        k_vals = sorted(maj_at_k_vals.keys())
        ax.plot(
            k_vals,
            [maj_at_k_vals[k] for k in k_vals],
            marker="s",
            linewidth=2,
            markersize=10,
            label="MAJ@K",
            color="#2ca02c",
            linestyle="--",
        )

    if reward_at_k_vals:
        k_vals = sorted(reward_at_k_vals.keys())
        ax.plot(
            k_vals,
            [reward_at_k_vals[k] for k in k_vals],
            marker="^",
            linewidth=2,
            markersize=10,
            label="REWARD@K",
            color="#d62728",
            linestyle=":",
        )

    ax.set_xlabel("K Value", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Metric Comparison Across K Values", fontsize=14, fontweight="bold")
    ax.set_xticks(all_k)
    ax.set_xticklabels([f"K={k}" for k in all_k], fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", fontsize=11)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_metrics_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_difficulty_breakdown(df, output_dir="."):
    """
    Bar chart of accuracy by difficulty level.
    """
    if df.empty or "difficulty" not in df.columns:
        return

    difficulties = ["easy", "medium", "hard", "very_hard"]
    counts = []
    corrects = []
    accs = []

    for d in difficulties:
        sub = df[df["difficulty"] == d]
        if len(sub) > 0:
            counts.append(len(sub))
            corrects.append(int(sub["correct"].sum()))
            accs.append(corrects[-1] / counts[-1])
        else:
            counts.append(0)
            corrects.append(0)
            accs.append(0)

    if sum(counts) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [DIFFICULTY_COLORS.get(d, "#333333") for d in difficulties]

    x = range(len(difficulties))
    bars = ax.bar(x, accs, color=colors, edgecolor="black", linewidth=1.2)

    ax.set_xlabel("Difficulty Level", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Difficulty Level", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{d.capitalize()}\n(n={c})" for d, c in zip(difficulties, counts)],
        fontsize=10,
    )
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, acc, cor, cnt in zip(bars, accs, corrects, counts):
        if cnt > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{acc:.1%}\n({cor}/{cnt})",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_difficulty_breakdown.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_domain_breakdown(df, output_dir="."):
    """
    Bar chart of accuracy by domain.
    """
    if df.empty or "domain" not in df.columns:
        return

    domains = sorted(df["domain"].unique())
    if not domains:
        return

    counts = []
    corrects = []
    accs = []

    for d in domains:
        sub = df[df["domain"] == d]
        counts.append(len(sub))
        corrects.append(int(sub["correct"].sum()))
        accs.append(corrects[-1] / counts[-1])

    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.cm.Set3
    colors = [cmap(i / len(domains)) for i in range(len(domains))]

    x = range(len(domains))
    bars = ax.bar(x, accs, color=colors, edgecolor="black", linewidth=1.2)

    ax.set_xlabel("Domain", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Problem Domain", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{d}\n(n={c})" for d, c in zip(domains, counts)],
        fontsize=9,
        rotation=15,
        ha="right",
    )
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, acc, cor, cnt in zip(bars, accs, corrects, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_domain_breakdown.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_selection_method_breakdown(df, output_dir="."):
    """
    Bar chart showing accuracy by selection method.
    """
    if df.empty or "selection_method" not in df.columns:
        return

    methods = df["selection_method"].value_counts().index.tolist()
    if not methods:
        return

    counts = []
    corrects = []
    accs = []

    for m in methods:
        sub = df[df["selection_method"] == m]
        counts.append(len(sub))
        corrects.append(int(sub["correct"].sum()))
        accs.append(corrects[-1] / counts[-1])

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.Paired
    colors = [cmap(i / len(methods)) for i in range(len(methods))]

    x = range(len(methods))
    bars = ax.bar(x, accs, color=colors, edgecolor="black", linewidth=1.2)

    ax.set_xlabel("Selection Method", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Selection Method", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{m}\n(n={c})" for m, c in zip(methods, counts)],
        fontsize=9,
        rotation=20,
        ha="right",
    )
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "egas_selection_method.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def generate_all_plots(
    df, pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir="."
):
    """
    Generate all consolidated plots.
    """
    print("\n[GENERATING PLOTS]")

    plot_pass_at_k_consolidated(pass_at_k_vals, output_dir)
    plot_maj_at_k_consolidated(maj_at_k_vals, output_dir)
    plot_reward_at_k_consolidated(reward_at_k_vals, output_dir)
    plot_all_metrics_consolidated(
        pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir
    )
    plot_metrics_comparison(pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir)
    plot_difficulty_breakdown(df, output_dir)
    plot_domain_breakdown(df, output_dir)
    plot_selection_method_breakdown(df, output_dir)

    print("[PLOTS COMPLETE]\n")


# ===================================================================
# VISUALIZATION — Revised consolidated plotting helpers
# ===================================================================
def _safe_div(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def _sorted_labels(values):
    return sorted(values, key=lambda value: (str(type(value)), str(value)))


def compute_eval_summary_metrics(results):
    if not results:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    y_true = [result.get("gt") for result in results]
    y_pred = [result.get("final_answer") for result in results]
    labels = _sorted_labels(
        {label for label in y_true + y_pred if label is not None}
    )

    accuracy = float(np.mean([pred == true for true, pred in zip(y_true, y_pred)]))
    precision_vals = []
    recall_vals = []
    f1_vals = []

    for label in labels:
        tp = sum(
            1 for true, pred in zip(y_true, y_pred) if true == label and pred == label
        )
        fp = sum(
            1 for true, pred in zip(y_true, y_pred) if true != label and pred == label
        )
        fn = sum(
            1 for true, pred in zip(y_true, y_pred) if true == label and pred != label
        )

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        precision_vals.append(precision)
        recall_vals.append(recall)
        f1_vals.append(f1)

    if not labels:
        return {"accuracy": accuracy, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precision_vals)),
        "recall": float(np.mean(recall_vals)),
        "f1": float(np.mean(f1_vals)),
    }


K_COLOR_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]

EVAL_METRIC_COLORS = {
    "accuracy": "#1f77b4",
    "precision": "#ff7f0e",
    "recall": "#2ca02c",
    "f1": "#d62728",
}


def _k_color_map(k_values):
    ordered_k_values = sorted(k_values)
    if not ordered_k_values:
        return {}
    if len(ordered_k_values) <= len(K_COLOR_PALETTE):
        return {
            k: K_COLOR_PALETTE[idx] for idx, k in enumerate(ordered_k_values)
        }
    cmap = plt.cm.tab20(np.linspace(0, 1, len(ordered_k_values)))
    return {k: cmap[idx] for idx, k in enumerate(ordered_k_values)}


def _save_figure(fig, output_path):
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def _plot_k_metric_axis(ax, metric_values, title, ylabel):
    if not metric_values:
        ax.text(0.5, 0.5, "No Data", ha="center", va="center", fontsize=13)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 1.0)
        return []

    k_values = sorted(metric_values.keys())
    values = [metric_values[k] for k in k_values]
    color_map = _k_color_map(k_values)
    colors = [color_map[k] for k in k_values]
    x_positions = np.arange(len(k_values))

    bars = ax.bar(
        x_positions, values, color=colors, edgecolor="black", linewidth=1.2
    )
    ax.set_xlabel("K Value", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"K={k}" for k in k_values], fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(bar.get_height() + 0.02, 0.98),
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color_map[k], edgecolor="black")
        for k in k_values
    ]
    ax.legend(
        legend_handles,
        [f"K={k}" for k in k_values],
        title="K Values",
        loc="upper left",
        fontsize=9,
    )
    return k_values


def plot_pass_at_k_consolidated(pass_at_k_vals, output_dir="."):
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_k_metric_axis(ax, pass_at_k_vals, "PASS@K - Consolidated", "PASS@K Accuracy")
    _save_figure(fig, os.path.join(output_dir, "egas_pass_at_k.png"))


def plot_maj_at_k_consolidated(maj_at_k_vals, output_dir="."):
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_k_metric_axis(
        ax,
        maj_at_k_vals,
        "Majority Voting @K - Consolidated",
        "MAJ@K Accuracy",
    )
    _save_figure(fig, os.path.join(output_dir, "egas_maj_at_k.png"))


def plot_reward_at_k_consolidated(reward_at_k_vals, output_dir="."):
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_k_metric_axis(
        ax,
        reward_at_k_vals,
        "Reward-Based Selection @K - Consolidated",
        "REWARD@K Accuracy",
    )
    _save_figure(fig, os.path.join(output_dir, "egas_reward_at_k.png"))


def plot_all_metrics_consolidated(
    pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir="."
):
    has_data = any([pass_at_k_vals, maj_at_k_vals, reward_at_k_vals])
    if not has_data:
        return

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    metric_specs = [
        ("PASS@K", pass_at_k_vals, "Accuracy", axes[0]),
        ("MAJ@K", maj_at_k_vals, "Accuracy", axes[1]),
        ("REWARD@K", reward_at_k_vals, "Accuracy", axes[2]),
    ]

    all_k_values = set()
    for title, values, ylabel, axis in metric_specs:
        all_k_values.update(_plot_k_metric_axis(axis, values, title, ylabel))

    if all_k_values:
        color_map = _k_color_map(all_k_values)
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=color_map[k], edgecolor="black")
            for k in sorted(all_k_values)
        ]
        fig.legend(
            legend_handles,
            [f"K={k}" for k in sorted(all_k_values)],
            title="K Values",
            loc="upper center",
            ncol=min(len(all_k_values), 6),
            fontsize=10,
            bbox_to_anchor=(0.5, 1.04),
        )

    fig.suptitle(
        "EGAS Selection Metrics - Consolidated View",
        fontsize=15,
        fontweight="bold",
        y=1.08,
    )
    _save_figure(fig, os.path.join(output_dir, "egas_all_metrics.png"))


def plot_metrics_comparison(
    pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir="."
):
    has_data = any([pass_at_k_vals, maj_at_k_vals, reward_at_k_vals])
    if not has_data:
        return

    all_k_values = sorted(
        set(pass_at_k_vals.keys())
        | set(maj_at_k_vals.keys())
        | set(reward_at_k_vals.keys())
    )
    if not all_k_values:
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    if pass_at_k_vals:
        k_values = sorted(pass_at_k_vals.keys())
        ax.plot(
            k_values,
            [pass_at_k_vals[k] for k in k_values],
            marker="o",
            linewidth=2.2,
            markersize=8,
            label="PASS@K",
            color="#1f77b4",
        )

    if maj_at_k_vals:
        k_values = sorted(maj_at_k_vals.keys())
        ax.plot(
            k_values,
            [maj_at_k_vals[k] for k in k_values],
            marker="s",
            linewidth=2.2,
            markersize=8,
            label="MAJ@K",
            color="#2ca02c",
        )

    if reward_at_k_vals:
        k_values = sorted(reward_at_k_vals.keys())
        ax.plot(
            k_values,
            [reward_at_k_vals[k] for k in k_values],
            marker="^",
            linewidth=2.2,
            markersize=8,
            label="REWARD@K",
            color="#d62728",
        )

    ax.set_xlabel("K Value", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("PASS@K vs MAJ@K vs REWARD@K", fontsize=14, fontweight="bold")
    ax.set_xticks(all_k_values)
    ax.set_xticklabels([f"K={k}" for k in all_k_values], fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", fontsize=11)

    _save_figure(fig, os.path.join(output_dir, "egas_metrics_comparison.png"))


def plot_eval_metrics_consolidated(eval_metrics, output_dir="."):
    if not eval_metrics:
        return

    metric_names = ["accuracy", "precision", "recall", "f1"]
    values = [eval_metrics.get(name, 0.0) for name in metric_names]
    colors = [EVAL_METRIC_COLORS[name] for name in metric_names]
    labels = [
        name.upper() if name == "f1" else name.capitalize() for name in metric_names
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    x_positions = np.arange(len(metric_names))
    bars = ax.bar(
        x_positions, values, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("Evaluation Metric", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Evaluation Metrics - Consolidated", fontsize=14, fontweight="bold")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(bar.get_height() + 0.02, 0.98),
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=EVAL_METRIC_COLORS[name], edgecolor="black")
        for name in metric_names
    ]
    ax.legend(legend_handles, labels, title="Metrics", loc="upper left", fontsize=10)

    _save_figure(fig, os.path.join(output_dir, "egas_eval_metrics.png"))


def plot_difficulty_breakdown(df, output_dir="."):
    if df.empty or "difficulty" not in df.columns:
        return

    difficulties = ["easy", "medium", "hard", "very_hard"]
    counts = []
    corrects = []
    accs = []

    for difficulty in difficulties:
        subset = df[df["difficulty"] == difficulty]
        counts.append(len(subset))
        correct_count = int(subset["correct"].sum()) if len(subset) else 0
        corrects.append(correct_count)
        accs.append(_safe_div(correct_count, len(subset)))

    if not any(counts):
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [
        DIFFICULTY_COLORS.get(difficulty, "#333333")
        for difficulty in difficulties
    ]
    x_positions = np.arange(len(difficulties))
    bars = ax.bar(
        x_positions, accs, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("Difficulty Level", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Difficulty Level", fontsize=14, fontweight="bold")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [
            f"{difficulty.capitalize()}\n(n={count})"
            for difficulty, count in zip(difficulties, counts)
        ],
        fontsize=10,
    )
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, acc, correct_count, count in zip(bars, accs, corrects, counts):
        if count:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(bar.get_height() + 0.02, 0.98),
                f"{acc:.1%}\n({correct_count}/{count})",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    _save_figure(fig, os.path.join(output_dir, "egas_difficulty_breakdown.png"))


def plot_domain_breakdown(df, output_dir="."):
    if df.empty or "domain" not in df.columns:
        return

    domains = sorted(df["domain"].unique())
    if not domains:
        return

    counts = []
    accs = []
    for domain in domains:
        subset = df[df["domain"] == domain]
        counts.append(len(subset))
        accs.append(_safe_div(int(subset["correct"].sum()), len(subset)))

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(domains)))
    x_positions = np.arange(len(domains))
    bars = ax.bar(
        x_positions, accs, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("Domain", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Problem Domain", fontsize=14, fontweight="bold")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [f"{domain}\n(n={count})" for domain, count in zip(domains, counts)],
        fontsize=9,
        rotation=15,
        ha="right",
    )
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(bar.get_height() + 0.02, 0.98),
            f"{acc:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    _save_figure(fig, os.path.join(output_dir, "egas_domain_breakdown.png"))


def plot_selection_method_breakdown(df, output_dir="."):
    if df.empty or "selection_method" not in df.columns:
        return

    methods = df["selection_method"].value_counts().index.tolist()
    if not methods:
        return

    counts = []
    accs = []
    for method in methods:
        subset = df[df["selection_method"] == method]
        counts.append(len(subset))
        accs.append(float(subset["correct"].mean()))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Paired(np.linspace(0, 1, len(methods)))
    x_positions = np.arange(len(methods))
    bars = ax.bar(
        x_positions, accs, color=colors, edgecolor="black", linewidth=1.2
    )

    ax.set_xlabel("Selection Method", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Selection Method", fontsize=14, fontweight="bold")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [f"{method}\n(n={count})" for method, count in zip(methods, counts)],
        fontsize=9,
        rotation=20,
        ha="right",
    )
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(bar.get_height() + 0.02, 0.98),
            f"{acc:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    _save_figure(fig, os.path.join(output_dir, "egas_selection_methods.png"))


def generate_all_plots(
    df, pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, eval_metrics, output_dir="."
):
    print("\n[GENERATING PLOTS]")
    plot_pass_at_k_consolidated(pass_at_k_vals, output_dir)
    plot_maj_at_k_consolidated(maj_at_k_vals, output_dir)
    plot_reward_at_k_consolidated(reward_at_k_vals, output_dir)
    plot_all_metrics_consolidated(
        pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir
    )
    plot_metrics_comparison(pass_at_k_vals, maj_at_k_vals, reward_at_k_vals, output_dir)
    plot_eval_metrics_consolidated(eval_metrics, output_dir)
    plot_difficulty_breakdown(df, output_dir)
    plot_domain_breakdown(df, output_dir)
    plot_selection_method_breakdown(df, output_dir)
    print("[PLOTS COMPLETE]\n")


def run_analysis(results, total_time):
    df = pd.DataFrame(results)
    if df.empty:
        print("No results.")
        return

    n = len(df)
    correct = int(df["correct"].sum())
    acc = _safe_div(correct, n)
    mv_correct = int(df["majority_correct"].sum())
    avg_paths = float(df["n_paths"].mean())
    eval_metrics = compute_eval_summary_metrics(results)

    print("\n" + "=" * 70)
    print("  EGAS — EXECUTION-GUIDED ADAPTIVE SEARCH — ANALYSIS")
    print("=" * 70)

    print(f"\n[ACCURACY] (n={n})")
    print(f"  EGAS (reward-based):  {correct}/{n} = {acc:.1%}")
    print(f"  Majority vote:        {mv_correct}/{n} = {mv_correct / n:.1%}")
    print(f"  EGAS gain:            {correct - mv_correct:+d} problems")

    print(f"\n[DIFFICULTY]")
    for difficulty in ["easy", "medium", "hard", "very_hard"]:
        subset = df[df["difficulty"] == difficulty]
        if len(subset) == 0:
            continue
        difficulty_correct = int(subset["correct"].sum())
        difficulty_budget = subset["n_paths"].mean()
        print(
            f"  {difficulty:>10s}: {difficulty_correct}/{len(subset)} = "
            f"{difficulty_correct / len(subset):.0%}  "
            f"(avg {difficulty_budget:.0f} paths)"
        )

    print(f"\n[DOMAIN]")
    for domain in sorted(df["domain"].unique()):
        subset = df[df["domain"] == domain]
        domain_correct = int(subset["correct"].sum())
        print(f"  {domain:>15s}: {domain_correct}/{len(subset)}")

    per_problem_rewards = [
        [1.0 if answer == result["gt"] else 0.0 for answer in result["all_answers"]]
        for result in results
    ]

    print(f"\n{'k':>3s}  {'pass@k':>8s}  {'maj@k':>8s}  {'reward@k':>9s}")
    print(f"{'---':>3s}  {'--------':>8s}  {'--------':>8s}  {'---------':>9s}")

    pass_at_k_vals = {}
    maj_at_k_vals = {}
    reward_at_k_vals = {}

    for k in EVAL_K_VALUES:
        pass_values = [
            pass_at_k(len(result["all_answers"]), result["n_path_correct"], k)
            for result in results
        ]
        maj_values = [
            maj_at_k(result["all_answers"], result["gt"], k) for result in results
        ]
        reward_values = [
            reward_at_k(result["all_answers"], rewards, result["gt"], k)
            for result, rewards in zip(results, per_problem_rewards)
        ]

        pass_at_k_vals[k] = float(np.mean(pass_values))
        maj_at_k_vals[k] = float(np.mean(maj_values))
        reward_at_k_vals[k] = float(np.mean(reward_values))

        print(
            f"{k:>3d}  {pass_at_k_vals[k]:>8.1%}  "
            f"{maj_at_k_vals[k]:>8.1%}  {reward_at_k_vals[k]:>9.1%}"
        )

    selection_gap_ks = [k for k in EVAL_K_VALUES if k > 1][-3:] or EVAL_K_VALUES[-3:]
    print(f"\n[SELECTION GAP]")
    for k in selection_gap_ks:
        gap = pass_at_k_vals[k] - maj_at_k_vals[k]
        reward_gap = pass_at_k_vals[k] - reward_at_k_vals[k]
        print(
            f"  k={k}: pass@k - maj@k = {gap:.1%} "
            f"| pass@k - reward@k = {reward_gap:.1%}"
        )

    print(f"\n[SELECTION METHOD]")
    for method, count in df["selection_method"].value_counts().items():
        subset = df[df["selection_method"] == method]
        method_acc = subset["correct"].mean()
        print(f"  {method}: {count} problems, {method_acc:.0%} accuracy")

    scout_correct = int(df["scout_correct"].sum())
    print(f"\n[SCOUT PHASE]")
    print(f"  Scout consensus correct: {scout_correct}/{n}")

    total_exec = int(df["n_exec_ok"].sum())
    total_paths = int(df["n_paths"].sum())
    print(f"\n[EXECUTION]")
    print(f"  Total paths: {total_paths} ({total_paths / n:.0f}/problem avg)")
    if total_paths:
        print(
            f"  Code execution success: {total_exec}/{total_paths} "
            f"= {total_exec / total_paths:.0%}"
        )

    easy_n = int((df["difficulty"] == "easy").sum())
    hard_n = int((df["difficulty"].isin(["hard", "very_hard"])).sum())
    print(f"\n[COMPUTE]")
    print(f"  Easy problems (low budget): {easy_n}/{n}")
    print(f"  Hard problems (high budget): {hard_n}/{n}")
    print(f"  Avg paths/problem: {avg_paths:.1f}")
    print(f"  Total time: {total_time:.0f}s | Per problem: {total_time / n:.1f}s")

    export = {
        "accuracy": float(acc),
        "majority_vote_acc": float(mv_correct / n),
        "n": n,
        "correct": correct,
        "k_values": EVAL_K_VALUES,
        "pass_at_k": {str(k): value for k, value in pass_at_k_vals.items()},
        "maj_at_k": {str(k): value for k, value in maj_at_k_vals.items()},
        "reward_at_k": {str(k): value for k, value in reward_at_k_vals.items()},
        "eval_metrics": eval_metrics,
        "difficulty_dist": df["difficulty"].value_counts().to_dict(),
        "domain_dist": df["domain"].value_counts().to_dict(),
        "avg_paths_per_problem": float(avg_paths),
        "total_time_s": float(total_time),
    }

    df.to_csv("egas_results.csv", index=False)
    with open("egas_analysis.json", "w") as output_file:
        json.dump(export, output_file, indent=2)

    output_dir = os.getcwd()
    print(f"\n[VISUALIZATION]")
    print("  Saved: egas_analysis.json")
    print("  Saved: egas_results.csv")
    try:
        generate_all_plots(
            df,
            pass_at_k_vals,
            maj_at_k_vals,
            reward_at_k_vals,
            eval_metrics,
            output_dir,
        )
    except Exception as exc:
        print(f"  Plot generation failed: {exc}")


# ===================================================================
# GRPO TRAINING STEP — Per-turn Code-PRM update
# ===================================================================
# TTT Config
TTT_EPOCHS = int(
    os.environ.get("EGAS_TTT_EPOCHS", "0")
)  # 0 = inference only, 80 = train
TTT_LR = float(os.environ.get("EGAS_TTT_LR", "1e-6"))
TTT_KL_BETA = float(os.environ.get("EGAS_TTT_KL_BETA", "0.001"))
TTT_CLIP_EPS = float(os.environ.get("EGAS_TTT_CLIP_EPS", "0.15"))
TTT_GRAD_CLIP = float(os.environ.get("EGAS_TTT_GRAD_CLIP", "0.5"))
TTT_MICRO_BS = int(os.environ.get("EGAS_TTT_MICRO_BS", "8"))
TTT_LORA_R = int(os.environ.get("EGAS_TTT_LORA_R", "128"))
TTT_LORA_ALPHA = int(os.environ.get("EGAS_TTT_LORA_ALPHA", "256"))
TTT_SAVE_EVERY = int(
    os.environ.get("EGAS_TTT_SAVE_EVERY", "5")
)  # checkpoint every N epochs
TTT_EVAL_EVERY = int(
    os.environ.get("EGAS_TTT_EVAL_EVERY", "10")
)  # re-generate + eval every N epochs
TTT_REFRESH_EVERY = int(
    os.environ.get("EGAS_TTT_REFRESH_EVERY", "5")
)  # recompute old_log_probs every N
TTT_RESUME_EPOCH = int(os.environ.get("EGAS_TTT_RESUME_EPOCH", "0"))


def _import_lrpo():
    """Import core functions from lrpo.py (in parent directory)."""
    import sys

    parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from lrpo import (
        compute_token_log_probs,
        compute_ref_log_probs,
        compute_grpo_loss,
    )

    return compute_token_log_probs, compute_ref_log_probs, compute_grpo_loss


def prepare_multiturn_batch(turns, tokenizer, max_length=4096):
    """
    Tokenize per-turn training data into GRPO-ready tensors.

    Unlike lrpo.py's prepare_multi_prompt_batch_cpu (which assumes
    single-turn: one user prompt + one assistant response), this
    handles multi-turn conversations correctly:

      Turn 1 (code_gen):
        prompt = [system, user: "problem"]
        response = "reasoning + ```python code```"

      Turn 2 (answer_extract):
        prompt = [system, user: "problem", assistant: "code", user: "output"]
        response = "The answer is \\boxed{225}"

    For each turn:
      1. Tokenize prompt_messages → prompt_ids (completion_mask=0)
      2. Tokenize response_text → response_ids (completion_mask=1)
      3. Concatenate → input_ids
      4. Left-truncate if > max_length

    Returns:
      input_ids:       [N, L] long
      attention_mask:   [N, L] long
      completion_mask:  [N, L-1] long (1 for response tokens only)
    """
    import torch

    all_input_ids = []
    all_attn_masks = []
    all_comp_masks = []

    for turn in turns:
        msgs = turn.get("prompt_messages", [])
        response = turn.get("response_text", "")

        # Tokenize prompt (all messages up to generation point)
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        # Tokenize response (the model's generation)
        response_ids = tokenizer.encode(response, add_special_tokens=False)

        # Concatenate
        full_ids = prompt_ids + response_ids
        prompt_len = len(prompt_ids)

        # Left-truncate if too long (keep the response, cut prompt)
        if len(full_ids) > max_length:
            excess = len(full_ids) - max_length
            full_ids = full_ids[excess:]
            prompt_len = max(prompt_len - excess, 0)

        all_input_ids.append(full_ids)
        all_attn_masks.append([1] * len(full_ids))

        # completion_mask: [L-1] — 1 for response tokens that predict next token
        # The target at position t is input_ids[t+1], so completion_mask[t]=1
        # means we train on predicting token t+1 from prefix up to t.
        tgt_len = len(full_ids) - 1
        cmask = [0] * tgt_len
        response_start = max(prompt_len - 1, 0)  # shifted by 1 for target alignment
        for j in range(response_start, tgt_len):
            cmask[j] = 1
        all_comp_masks.append(cmask)

    # Pad to max length in batch
    max_l = max(len(ids) for ids in all_input_ids)
    pad_id = tokenizer.pad_token_id or 0

    padded_ids = []
    padded_attn = []
    padded_cmask = []
    for ids, attn, cmask in zip(all_input_ids, all_attn_masks, all_comp_masks):
        pad_len = max_l - len(ids)
        padded_ids.append([pad_id] * pad_len + ids)  # left-pad
        padded_attn.append([0] * pad_len + attn)
        cmask_pad = max_l - 1 - len(cmask)
        padded_cmask.append([0] * cmask_pad + cmask)

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attn, dtype=torch.long),
        "completion_mask": torch.tensor(padded_cmask, dtype=torch.long),
    }


def setup_training_model(model_path, device):
    """
    Load model with LoRA for training.
    Returns (model, tokenizer, optimizer).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map={"": device},
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=TTT_LORA_R,
        lora_alpha=TTT_LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.train()

    # Load existing adapter weights if available
    if LORA_ADAPTER_DIR and os.path.isfile(
        os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
    ):
        from peft import set_peft_model_state_dict
        import safetensors.torch

        state = safetensors.torch.load_file(
            os.path.join(LORA_ADAPTER_DIR, "adapter_model.safetensors")
        )
        set_peft_model_state_dict(model, state)
        print(f"  Loaded LoRA weights from {LORA_ADAPTER_DIR}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TTT_LR, betas=(0.9, 0.999), eps=1e-8
    )

    return model, tokenizer, optimizer


def grpo_step(
    model, optimizer, batch_turns, all_old_lp, all_ref_lp, batch_indices, device
):
    """
    ONE GRPO update on a batch of turns (5 problems worth).

    1. Forward each microbatch within this batch, accumulate gradients
    2. ONE optimizer.step()

    Args:
        model:          LoRA model
        optimizer:      AdamW
        batch_turns:    dict with input_ids, attn_mask, comp_mask, advantages (all CPU)
        all_old_lp:     [N_total, L-1] frozen old log-probs (CPU)
        all_ref_lp:     [N_total, L-1] frozen ref log-probs or None (CPU)
        batch_indices:  indices into all_old_lp/all_ref_lp for this batch
        device:         cuda device

    Returns stats dict.
    """
    import torch
    import torch.nn.utils as tutils

    _, _, compute_grpo_loss = _import_lrpo()

    ids = batch_turns["input_ids"]  # [B, L] CPU
    attn = batch_turns["attn_mask"]  # [B, L] CPU
    cmask = batch_turns["comp_mask"]  # [B, L-1] CPU
    advs = batch_turns["advantages"]  # [B] CPU
    n = ids.shape[0]
    n_microbatches = max((n + TTT_MICRO_BS - 1) // TTT_MICRO_BS, 1)

    total_loss = 0.0
    total_kl = 0.0
    total_clip = 0.0
    n_mb = 0

    optimizer.zero_grad(set_to_none=True)

    for s in range(0, n, TTT_MICRO_BS):
        e = min(s + TTT_MICRO_BS, n)

        mb_ids = ids[s:e].to(device)
        mb_attn = attn[s:e].to(device)
        mb_cmask = cmask[s:e].to(device)
        mb_adv = advs[s:e].to(device)

        # Map to global indices for old_lp/ref_lp
        global_idx = batch_indices[s:e]
        mb_old = all_old_lp[global_idx].to(device)
        mb_ref = all_ref_lp[global_idx].to(device) if all_ref_lp is not None else None

        loss_dict = compute_grpo_loss(
            model,
            mb_ids,
            mb_attn,
            mb_cmask,
            mb_adv,
            mb_old,
            batch_ref_log_probs=mb_ref,
            clip_eps=TTT_CLIP_EPS,
            kl_beta=TTT_KL_BETA,
        )

        (loss_dict["total_loss"] / n_microbatches).backward()
        total_loss += loss_dict["grpo_loss_val"]
        total_kl += loss_dict["kl_penalty_val"]
        total_clip += loss_dict["clip_fraction"]
        n_mb += 1

    grad_norm = tutils.clip_grad_norm_(model.parameters(), TTT_GRAD_CLIP)
    optimizer.step()

    return {
        "loss": total_loss / max(n_mb, 1),
        "kl": total_kl / max(n_mb, 1),
        "clip_frac": total_clip / max(n_mb, 1),
        "grad_norm": float(grad_norm),
    }


def compute_all_references(model, input_ids, attn_mask, device):
    """Compute old_log_probs and ref_log_probs for ALL turns at once."""
    import torch

    compute_token_log_probs, compute_ref_log_probs, _ = _import_lrpo()

    n = input_ids.shape[0]
    old_chunks, ref_chunks = [], []
    for s in range(0, n, TTT_MICRO_BS):
        e = min(s + TTT_MICRO_BS, n)
        ids = input_ids[s:e].to(device)
        att = attn_mask[s:e].to(device)
        with torch.no_grad():
            old_chunks.append(compute_token_log_probs(model, ids, att).cpu())
            if TTT_KL_BETA > 0:
                ref_chunks.append(compute_ref_log_probs(model, ids, att).cpu())
    old_lp = torch.cat(old_chunks, dim=0)
    ref_lp = torch.cat(ref_chunks, dim=0) if ref_chunks else None
    return old_lp, ref_lp


def save_lora_and_sync(model):
    """Save LoRA adapter weights and sync to vLLM."""
    if not LORA_ADAPTER_DIR:
        print("  [TTT] No LORA_ADAPTER_DIR set, skipping save")
        return False

    # Save adapter
    unwrapped = model
    while hasattr(unwrapped, "module"):
        unwrapped = unwrapped.module
    unwrapped.save_pretrained(LORA_ADAPTER_DIR)
    print(f"  [TTT] Saved LoRA weights to {LORA_ADAPTER_DIR}")

    # Sync to vLLM
    return sync_lora_to_vllm(LORA_ADAPTER_DIR)


# ===================================================================
# TTT OUTER LOOP — Generate → Reward → Train → Sync → Re-evaluate
# ===================================================================
def run_ttt(client, problems, gt_answers, initial_grpo_batches=None):
    """
    Test-Time Training with Code-PRM per-turn process rewards.

    INTERLEAVED generation and training — each batch generates from
    the LATEST model, then trains immediately:

      Epoch 1:
        Batch 1 (problems 0-4):   generate → reward → GRPO update → sync LoRA
        Batch 2 (problems 5-9):   generate (updated model) → reward → update → sync
        ...
        Batch 6 (problems 25-29): generate → reward → update → sync
      Epoch 2: (model is 6 updates better)
        repeat with fresh generations
      ...
      Epoch 80:

    Per epoch:  6 batches × 1 GRPO update = 6 updates, 6 LoRA syncs
    80 epochs:  480 GRPO updates, 480 LoRA syncs
    Each batch always uses the latest LoRA weights → no stale data.
    """
    import torch

    if TTT_EPOCHS <= 0:
        return None

    device = torch.device("cuda:0")

    # Resolve base model path
    base_model_path = os.environ.get("EGAS_BASE_MODEL_PATH", "")
    if not base_model_path:
        models_dir = os.path.expanduser("~/lookahead/lookahead_codes/models/local")
        base_model_path = os.path.join(models_dir, "Qwen2.5-Math-1.5B-Instruct")
        if not os.path.isdir(base_model_path):
            base_model_path = "Qwen/Qwen2.5-Math-1.5B-Instruct"

    ckpt_dir = os.path.join(
        os.path.dirname(LORA_ADAPTER_DIR) if LORA_ADAPTER_DIR else ".", "checkpoints"
    )
    os.makedirs(ckpt_dir, exist_ok=True)

    # Build task list
    task_list = [
        (idx, p, gt)
        for idx, (p, gt) in enumerate(zip(problems, gt_answers))
        if gt is not None
    ]
    n_problems = len(task_list)
    batch_size = min(PROBLEM_BATCH_SIZE, n_problems)
    updates_per_epoch = max((n_problems + batch_size - 1) // batch_size, 1)

    print(f"\n{'=' * 70}")
    print(f"  TTT: Code-PRM Test-Time Training (interleaved)")
    print(f"{'=' * 70}")
    print(f"  Epochs:           {TTT_EPOCHS}")
    print(f"  Problems:         {n_problems}")
    print(f"  Batch size:       {batch_size} problems")
    print(f"  Updates/epoch:    {updates_per_epoch}")
    print(f"  Total updates:    {TTT_EPOCHS * updates_per_epoch}")
    print(f"  Microbatch:       {TTT_MICRO_BS} turns")
    print(f"  LR: {TTT_LR}  KL: {TTT_KL_BETA}  Clip: {TTT_CLIP_EPS}")
    print(f"  Checkpoint:       every {TTT_SAVE_EVERY} epochs (max 2 kept)")
    print(f"  Full eval:        every {TTT_EVAL_EVERY} epochs")
    if TTT_RESUME_EPOCH > 0:
        print(f"  Resume from:      epoch {TTT_RESUME_EPOCH}")
    print(f"  Base model:       {base_model_path}")
    print(f"  LoRA adapter:     {LORA_ADAPTER_DIR}")
    print(f"{'=' * 70}\n")

    # ---- Setup training model ----
    model, tokenizer, optimizer = setup_training_model(base_model_path, device)

    if TTT_RESUME_EPOCH > 0:
        opt_path = os.path.join(ckpt_dir, f"epoch_{TTT_RESUME_EPOCH}", "optimizer.pt")
        if os.path.isfile(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))
            print(f"  Resumed optimizer from {opt_path}")

    _, _, compute_grpo_loss_fn = _import_lrpo()
    compute_lp, compute_ref, _ = _import_lrpo()

    best_acc = 0.0
    history = []
    global_step = 0
    final_results = None

    for epoch in range(TTT_RESUME_EPOCH, TTT_EPOCHS):
        epoch_num = epoch + 1
        t0 = time.time()
        epoch_loss = 0.0
        epoch_kl = 0.0
        epoch_clip = 0.0
        epoch_grad = 0.0
        epoch_correct = 0
        epoch_total = 0
        n_updates = 0
        epoch_problem_results = []  # per-problem results for pass@k / maj@k

        # Shuffle problem order each epoch
        shuffled_tasks = task_list.copy()
        np.random.shuffle(shuffled_tasks)

        # ---- Iterate: generate batch → train → sync ----
        for b_start in range(0, n_problems, batch_size):
            b_end = min(b_start + batch_size, n_problems)
            batch = shuffled_tasks[b_start:b_end]

            # ---- Generate paths for this batch (uses latest LoRA) ----
            batch_training_turns = []
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futures = {
                    pool.submit(solve_problem, client, p, idx): (idx, p, gt)
                    for idx, p, gt in batch
                }
                for fut in as_completed(futures):
                    idx, _, gt = futures[fut]
                    try:
                        final, meta = fut.result()
                    except Exception as e:
                        print(f"    #{idx} FAILED: {e}")
                        continue

                    epoch_correct += int(final == gt)
                    epoch_total += 1
                    epoch_problem_results.append(
                        {
                            "gt": gt,
                            "all_answers": meta["all_answers"],
                            "n_path_correct": sum(
                                1 for a in meta["all_answers"] if a == gt
                            ),
                        }
                    )

                    grpo = meta.get("grpo_batch", {})
                    batch_training_turns.extend(grpo.get("training_turns", []))

            if not batch_training_turns:
                continue

            # ---- Tokenize this batch's turns ----
            packed = prepare_multiturn_batch(
                batch_training_turns,
                tokenizer,
                max_length=MAX_MODEL_LEN,
            )
            b_ids = packed["input_ids"]
            b_attn = packed["attention_mask"]
            b_cmask = packed["completion_mask"]
            b_advs = torch.tensor(
                [t.get("advantage", 0.0) for t in batch_training_turns],
                dtype=torch.float32,
            )
            n_turns = b_ids.shape[0]

            # ---- Compute old_log_probs for THIS batch (fresh, not stale) ----
            # Use eval mode to disable dropout — matches vLLM generation
            # (vLLM has no dropout, so old_lp should be deterministic too)
            model.eval()
            old_chunks, ref_chunks = [], []
            for s in range(0, n_turns, TTT_MICRO_BS):
                e = min(s + TTT_MICRO_BS, n_turns)
                ids = b_ids[s:e].to(device)
                att = b_attn[s:e].to(device)
                with torch.no_grad():
                    old_chunks.append(compute_lp(model, ids, att).cpu())
                    if TTT_KL_BETA > 0:
                        ref_chunks.append(compute_ref(model, ids, att).cpu())
            old_lp = torch.cat(old_chunks, dim=0)
            ref_lp = torch.cat(ref_chunks, dim=0) if ref_chunks else None
            model.train()

            # ---- GRPO update: accumulate microbatches → 1 step ----
            n_microbatches = max((n_turns + TTT_MICRO_BS - 1) // TTT_MICRO_BS, 1)
            optimizer.zero_grad(set_to_none=True)

            batch_loss = 0.0
            batch_kl = 0.0
            batch_clip = 0.0

            perm = torch.randperm(n_turns)
            for s in range(0, n_turns, TTT_MICRO_BS):
                e = min(s + TTT_MICRO_BS, n_turns)
                idx = perm[s:e]

                loss_dict = compute_grpo_loss_fn(
                    model,
                    b_ids[idx].to(device),
                    b_attn[idx].to(device),
                    b_cmask[idx].to(device),
                    b_advs[idx].to(device),
                    old_lp[idx].to(device),
                    batch_ref_log_probs=ref_lp[idx].to(device)
                    if ref_lp is not None
                    else None,
                    clip_eps=TTT_CLIP_EPS,
                    kl_beta=TTT_KL_BETA,
                )
                (loss_dict["total_loss"] / n_microbatches).backward()
                batch_loss += loss_dict["grpo_loss_val"]
                batch_kl += loss_dict["kl_penalty_val"]
                batch_clip += loss_dict["clip_fraction"]

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), TTT_GRAD_CLIP
            )
            optimizer.step()

            # ---- Sync LoRA to vLLM immediately ----
            sync_ok = save_lora_and_sync(model)
            if not sync_ok:
                print("  [TTT] WARNING: LoRA sync failed — retrying once ...")
                time.sleep(1)
                sync_ok = sync_lora_to_vllm(LORA_ADAPTER_DIR)
                if not sync_ok:
                    print(
                        "  [TTT] ERROR: LoRA sync failed twice — "
                        "vLLM is serving stale weights!"
                    )
            torch.cuda.empty_cache()

            n_mb = max(n_microbatches, 1)
            stats_loss = batch_loss / n_mb
            stats_kl = batch_kl / n_mb
            stats_clip = batch_clip / n_mb

            epoch_loss += stats_loss
            epoch_kl += stats_kl
            epoch_clip += stats_clip
            epoch_grad += float(grad_norm)
            n_updates += 1
            global_step += 1

            print(
                f"    step {global_step}: "
                f"loss={stats_loss:.4f} kl={stats_kl:.4f} "
                f"grad={float(grad_norm):.3f} "
                f"turns={n_turns} "
                f"acc={epoch_correct}/{epoch_total}"
            )

            # Wandb per-step
            if HAS_WANDB and wandb.run is not None:
                wandb.log(
                    {
                        "train/step": global_step,
                        "train/loss": stats_loss,
                        "train/kl": stats_kl,
                        "train/clip_frac": stats_clip,
                        "train/grad_norm": float(grad_norm),
                        "train/epoch": epoch_num,
                        "train/batch_turns": n_turns,
                    },
                    step=global_step,
                )

        # ---- Epoch summary ----
        avg_loss = epoch_loss / max(n_updates, 1)
        epoch_acc = epoch_correct / max(epoch_total, 1)
        elapsed = time.time() - t0
        print(
            f"\n  Epoch {epoch_num}/{TTT_EPOCHS}: "
            f"loss={avg_loss:.4f} "
            f"acc={epoch_correct}/{epoch_total}={epoch_acc:.1%} "
            f"grad={epoch_grad / max(n_updates, 1):.3f} "
            f"updates={n_updates} | {elapsed:.0f}s"
        )

        if HAS_WANDB and wandb.run is not None:
            epoch_log = {
                "epoch/num": epoch_num,
                "epoch/accuracy": epoch_acc,
                "epoch/loss": avg_loss,
                "epoch/best": best_acc,
            }
            if epoch_problem_results:
                for k in EVAL_K_VALUES:
                    p_vals = [
                        pass_at_k(len(r["all_answers"]), r["n_path_correct"], k)
                        for r in epoch_problem_results
                    ]
                    epoch_log[f"epoch/pass@{k}"] = float(np.mean(p_vals))
                    m_vals = [
                        maj_at_k(r["all_answers"], r["gt"], k)
                        for r in epoch_problem_results
                    ]
                    epoch_log[f"epoch/maj@{k}"] = float(np.mean(m_vals))
            wandb.log(epoch_log, step=global_step)

        # ---- Checkpoint (max 2 recent + best) ----
        if epoch_num % TTT_SAVE_EVERY == 0 or epoch_num == TTT_EPOCHS:
            epoch_ckpt = os.path.join(ckpt_dir, f"epoch_{epoch_num}")
            os.makedirs(epoch_ckpt, exist_ok=True)
            unwrapped = model
            while hasattr(unwrapped, "module"):
                unwrapped = unwrapped.module
            unwrapped.save_pretrained(epoch_ckpt)
            torch.save(optimizer.state_dict(), os.path.join(epoch_ckpt, "optimizer.pt"))
            print(f"  Checkpoint: {epoch_ckpt}")

            import glob, shutil

            all_ckpts = sorted(
                glob.glob(os.path.join(ckpt_dir, "epoch_*")),
                key=lambda p: int(os.path.basename(p).split("_")[1]),
            )
            while len(all_ckpts) > 2:
                old = all_ckpts.pop(0)
                shutil.rmtree(old, ignore_errors=True)
                print(f"  Removed: {os.path.basename(old)}")

        # ---- Best model tracking ----
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            best_ckpt = os.path.join(ckpt_dir, "best")
            os.makedirs(best_ckpt, exist_ok=True)
            unwrapped = model
            while hasattr(unwrapped, "module"):
                unwrapped = unwrapped.module
            unwrapped.save_pretrained(best_ckpt)
            print(f"  New best: {epoch_acc:.1%} → {best_ckpt}")

        # ---- Full eval at intervals ----
        if epoch_num % TTT_EVAL_EVERY == 0 or epoch_num == TTT_EPOCHS:
            print(
                f"\n  --- Full eval at epoch {epoch_num} "
                f"({len(task_list)} problems, all parallel) ---"
            )
            eval_results = []
            with ThreadPoolExecutor(max_workers=len(task_list)) as pool:
                futures = {
                    pool.submit(solve_problem, client, p, idx): (idx, p, gt)
                    for idx, p, gt in task_list
                }
                for fut in as_completed(futures):
                    idx, _, gt = futures[fut]
                    try:
                        final, meta = fut.result()
                    except Exception:
                        continue
                    eval_results.append(
                        {
                            "idx": idx,
                            "gt": gt,
                            "final_answer": final,
                            "correct": final == gt,
                            "majority_answer": meta["majority_answer"],
                            "majority_correct": meta["majority_answer"] == gt,
                            "all_answers": meta["all_answers"],
                            "n_path_correct": sum(
                                1 for a in meta["all_answers"] if a == gt
                            ),
                            "is_confident": meta["is_confident"],
                            "vote_count": meta["vote_count"],
                            "selection_method": meta["selection_method"],
                            "difficulty": meta["difficulty"],
                            "domain": meta["domain"],
                            "n_paths": meta["n_paths"],
                            "n_exec_ok": meta["n_exec_ok"],
                            "scout_correct": meta.get("scout_consensus") == gt,
                            "total_time": meta["total_time"],
                        }
                    )

            eval_acc = sum(r["correct"] for r in eval_results) / max(
                len(eval_results), 1
            )
            run_analysis(eval_results, time.time() - t0)

            if eval_acc > best_acc:
                best_acc = eval_acc
                best_ckpt = os.path.join(ckpt_dir, "best")
                os.makedirs(best_ckpt, exist_ok=True)
                unwrapped = model
                while hasattr(unwrapped, "module"):
                    unwrapped = unwrapped.module
                unwrapped.save_pretrained(best_ckpt)
                print(f"  New best (eval): {eval_acc:.1%} → {best_ckpt}")

            if HAS_WANDB and wandb.run is not None:
                eval_log = {"eval/epoch": epoch_num, "eval/accuracy": eval_acc}
                for k in EVAL_K_VALUES:
                    p_vals = [
                        pass_at_k(len(r["all_answers"]), r["n_path_correct"], k)
                        for r in eval_results
                    ]
                    eval_log[f"eval/pass@{k}"] = float(np.mean(p_vals))
                    m_vals = [
                        maj_at_k(r["all_answers"], r["gt"], k) for r in eval_results
                    ]
                    eval_log[f"eval/maj@{k}"] = float(np.mean(m_vals))
                wandb.log(eval_log, step=global_step)

            final_results = eval_results

        history.append(
            {
                "epoch": epoch_num,
                "accuracy": epoch_acc,
                "loss": avg_loss,
                "time_s": elapsed,
            }
        )

    # Save history
    with open(os.path.join(ckpt_dir, "ttt_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n  TTT done. Best: {best_acc:.1%}")

    del model, tokenizer, optimizer
    torch.cuda.empty_cache()
    return final_results


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_start = time.time()
    vllm_proc = None

    if SKIP_VLLM_LAUNCH:
        print(f"Using external vLLM server at port {VLLM_PORT} ...")
    else:
        vllm_proc = launch_vllm()

    try:
        client = OpenAI(base_url=f"http://127.0.0.1:{VLLM_PORT}/v1", api_key="dummy")

        # ---- Wandb init ----
        if HAS_WANDB and os.environ.get("WANDB_API_KEY"):
            wandb.init(
                project=WANDB_PROJECT,
                name=WANDB_RUN_NAME or f"egas_{MODEL_NAME}",
                config={
                    "model": MODEL_NAME,
                    "dataset": DATASET_NAME,
                    "n_problems": N_PROBLEMS,
                    "max_model_len": MAX_MODEL_LEN,
                    "scout_paths": SCOUT_PATHS,
                    "scout_temp": SCOUT_TEMP,
                    "budget_easy": BUDGET_EASY,
                    "budget_medium": BUDGET_MEDIUM,
                    "budget_hard": BUDGET_HARD,
                    "budget_very_hard": BUDGET_VERY_HARD,
                    "problem_batch_size": PROBLEM_BATCH_SIZE,
                    "lora_adapter_dir": LORA_ADAPTER_DIR or "none",
                },
            )
            print(f"Wandb: {WANDB_PROJECT}/{WANDB_RUN_NAME}")
        else:
            print("Wandb: disabled (no API key or wandb not installed)")

        print("Loading dataset ...")
        ds_dict = load_dataset(DATASET_NAME)
        split = "test" if "test" in ds_dict else "train"
        ds = ds_dict[split]

        problems, gt_answers = [], []
        for row in ds.select(range(min(N_PROBLEMS, len(ds)))):
            p = row.get("problem") or row.get("Question") or row.get("prompt") or ""
            a = str(
                row.get("answer") or row.get("Answer") or row.get("solution") or ""
            ).strip()
            problems.append(p)
            m = re.search(r"(\d+)", a)
            gt_answers.append(int(m.group(1)) if m else None)

        # ---- Solve problems in parallel batches ----
        # Each problem internally spawns ~8-20 parallel paths via threads.
        # vLLM continuous batching handles all concurrent requests on GPU.
        # PROBLEM_BATCH_SIZE=5 × ~12 paths = ~60 concurrent vLLM requests.
        results = []
        grpo_batches = []
        task_list = [
            (idx, p, gt)
            for idx, (p, gt) in enumerate(zip(problems, gt_answers))
            if gt is not None
        ]

        for batch_start in range(0, len(task_list), PROBLEM_BATCH_SIZE):
            batch = task_list[batch_start : batch_start + PROBLEM_BATCH_SIZE]
            batch_ids = [t[0] for t in batch]
            print(
                f"\n  Batch {batch_start // PROBLEM_BATCH_SIZE + 1}: "
                f"problems {batch_ids}"
            )

            with ThreadPoolExecutor(max_workers=PROBLEM_BATCH_SIZE) as pool:
                futures = {
                    pool.submit(solve_problem, client, p, idx): (idx, p, gt)
                    for idx, p, gt in batch
                }

                for fut in as_completed(futures):
                    idx, _, gt = futures[fut]
                    try:
                        final, meta = fut.result()
                    except Exception as e:
                        print(f"  #{idx} FAILED: {e}")
                        continue

                    is_correct = final == gt
                    mv_correct = meta["majority_answer"] == gt
                    n_path_correct = sum(1 for a in meta["all_answers"] if a == gt)
                    scout_hit = meta.get("scout_consensus") == gt

                    # Collect GRPO batch
                    grpo = meta.get("grpo_batch", {})
                    grpo["idx"] = idx
                    grpo["gt"] = gt
                    grpo_batches.append(grpo)

                    results.append(
                        {
                            "idx": idx,
                            "gt": gt,
                            "final_answer": final,
                            "correct": is_correct,
                            "majority_answer": meta["majority_answer"],
                            "majority_correct": mv_correct,
                            "all_answers": meta["all_answers"],
                            "n_path_correct": n_path_correct,
                            "is_confident": meta["is_confident"],
                            "vote_count": meta["vote_count"],
                            "selection_method": meta["selection_method"],
                            "difficulty": meta["difficulty"],
                            "domain": meta["domain"],
                            "n_paths": meta["n_paths"],
                            "n_exec_ok": meta["n_exec_ok"],
                            "scout_correct": scout_hit,
                            "total_time": meta["total_time"],
                        }
                    )

                    running_acc = sum(r["correct"] for r in results) / len(results)
                    running_mv_acc = sum(r["majority_correct"] for r in results) / len(
                        results
                    )
                    print(
                        f"  #{idx}  GT={gt} Final={final} "
                        f"{'OK' if is_correct else 'WRONG'}  "
                        f"Diff={meta['difficulty']}  "
                        f"Paths={meta['n_paths']}  "
                        f"Acc={running_acc:.1%}  "
                        f"[{len(results)}/{len(task_list)}]"
                    )

                    # ---- Wandb: log per-problem metrics ----
                    if HAS_WANDB and wandb.run is not None:
                        step = len(results)
                        wandb.log(
                            {
                                "problem/idx": idx,
                                "problem/correct": int(is_correct),
                                "problem/majority_correct": int(mv_correct),
                                "problem/n_paths": meta["n_paths"],
                                "problem/n_exec_ok": meta["n_exec_ok"],
                                "problem/n_path_correct": n_path_correct,
                                "problem/difficulty": {
                                    "easy": 0,
                                    "medium": 1,
                                    "hard": 2,
                                    "very_hard": 3,
                                }.get(meta["difficulty"], -1),
                                "problem/time_s": meta["total_time"],
                                "running/accuracy": running_acc,
                                "running/majority_acc": running_mv_acc,
                                "running/n_solved": step,
                            },
                            step=step,
                        )

        total_time = time.time() - t_start
        run_analysis(results, total_time)

        # ---- Export per-turn GRPO training data ----
        # Each turn is a separate training example with its own reward.
        # Turns are grouped by turn_type for advantage computation:
        #   code_gen turns → compared against other code_gen turns
        #   answer_extract turns → compared against other answer_extract turns
        #
        # Format per training example (compatible with lrpo.py):
        #   prompt_messages: chat messages UP TO the assistant turn
        #   response_text:   the assistant's generation (completion_mask=1)
        #   reward:          per-turn Code-PRM reward
        #   advantage:       standardized within turn_type group
        #
        # To feed into lrpo.py:
        #   input_ids = tokenize(prompt_messages + response_text)
        #   completion_mask = 1 for response_text tokens only
        #   advantage = pre-computed per-turn advantage
        grpo_export = []
        for batch in grpo_batches:
            grpo_export.append(
                {
                    "idx": batch.get("idx"),
                    "gt": batch.get("gt"),
                    "prompt": batch.get("prompt", "")[:500],
                    "candidates": batch.get("candidates", []),
                    "selection_context": batch.get("selection_context", {}),
                    "group_stats": batch.get("group_stats", {}),
                    "training_turns": [
                        {
                            "prompt_messages": t.get("prompt_messages", []),
                            "response_text": t.get("response_text", "")[:2000],
                            "turn_type": t.get("turn_type"),
                            "reward": t.get("reward"),
                            "advantage": t.get("advantage"),
                            "breakdown": t.get("breakdown"),
                        }
                        for t in batch.get("training_turns", [])
                    ],
                }
            )
        with open("egas_grpo_data.json", "w") as f:
            json.dump(grpo_export, f, indent=2)
        n_turns = sum(len(b.get("training_turns", [])) for b in grpo_export)
        n_code = sum(
            1
            for b in grpo_export
            for t in b.get("training_turns", [])
            if t.get("turn_type") == "code_gen"
        )
        n_answer = sum(
            1
            for b in grpo_export
            for t in b.get("training_turns", [])
            if t.get("turn_type") == "answer_extract"
        )
        print(
            f"Saved per-turn GRPO data: egas_grpo_data.json "
            f"({len(grpo_export)} problems, {n_turns} training turns: "
            f"{n_code} code_gen + {n_answer} answer_extract)"
        )

        # ---- TTT: Test-Time Training rounds ----
        if TTT_EPOCHS > 0:
            ttt_results = run_ttt(client, problems, gt_answers, grpo_batches)
            if ttt_results:
                total_time_ttt = time.time() - t_start
                print("\n  === TTT Final Evaluation ===")
                run_analysis(ttt_results, total_time_ttt)

    finally:
        if vllm_proc is not None:
            print("\nShutting down vLLM ...")
            vllm_proc.terminate()
            vllm_proc.wait()
        print("Done.")


if __name__ == "__main__":
    main()
