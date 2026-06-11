#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Paged Eviction Benchmark — WikiText-2 Evaluation
=================================================

Evaluates multiple KV-cache eviction strategies on the WikiText-2 dataset
with respect to:
  - Perplexity        (language modelling quality vs. context length)
  - Throughput        (tokens / second, decode phase)
  - Time to First Token (TTFT, seconds)
  - Compression Ratio  (1 − evicted_tokens / total_tokens)

Supported methods
-----------------
  none            Full Cache (no eviction, baseline)
  streamingLLM    StreamingLLM (Xiao et al., 2023)
  inverse_key_l2  Inverse Key L2-Norm (Devoto et al., 2024)
  local           PagedEviction local  (EACL 2026)
  global          PagedEviction global (EACL 2026)
  keydiff         KeyDiff (Park et al., NeurIPS 2025)

Usage
-----
  python benchmarks/paged_eviction_eval.py \\
      --model meta-llama/Meta-Llama-3-8B \\
      --methods none streamingLLM inverse_key_l2 local global keydiff \\
      --context-lengths 512 1024 2048 4096 \\
      --cache-budget 512 \\
      --output-dir results/paged_eviction \\
      --num-samples 50

Requirements
------------
  pip install datasets transformers vllm torch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    method: str
    context_length: int
    cache_budget: int
    perplexity: float
    throughput_tok_per_sec: float
    ttft_sec: float
    compression_ratio: float          # fraction of tokens retained
    num_samples: int
    total_decode_tokens: int
    total_time_sec: float
    error: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchmarkConfig:
    model: str
    methods: List[str]
    context_lengths: List[int]
    cache_budget: int = 512
    initial_blocks: int = 1
    topk_blocks: int = 3
    num_samples: int = 50
    max_new_tokens: int = 1           # 1 for PPL eval (next-token prediction)
    output_dir: str = "results/paged_eviction"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    enable_prefix_caching: bool = False   # Off for fair eviction comparison
    dataset_split: str = "test"


# ---------------------------------------------------------------------------
# WikiText-2 helpers
# ---------------------------------------------------------------------------

def load_wikitext2(split: str = "test") -> List[str]:
    """Load WikiText-2 and return a list of non-empty article strings."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install the `datasets` package: pip install datasets")

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    texts = [row["text"] for row in dataset if row["text"].strip()]
    return texts


def build_sliding_window_chunks(
    text: str,
    tokenizer,
    context_length: int,
    stride: int | None = None,
) -> List[Tuple[List[int], int]]:
    """Encode ``text`` and return overlapping chunks of ``context_length`` tokens.

    Each chunk is a tuple: (full_token_ids, num_new_tokens_to_score).
    ``num_new_tokens_to_score`` is the number of tokens at the end of the
    chunk that are *not* covered by the previous chunk (PPL sliding window).

    Args:
        text:           raw text
        tokenizer:      HF tokenizer
        context_length: maximum token budget per chunk (context window)
        stride:         step between windows (default: context_length // 2)

    Returns:
        List of (token_ids, num_scored_tokens) pairs.
    """
    if stride is None:
        stride = context_length // 2

    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    all_ids = enc["input_ids"][0].tolist()
    n = len(all_ids)
    if n < 2:
        return []

    chunks = []
    prev_end = 0
    for begin in range(0, n, stride):
        end = min(begin + context_length, n)
        chunk_ids = all_ids[begin:end]
        # Number of new tokens relative to the previous window
        num_new = end - max(prev_end, begin)
        if num_new > 0:
            chunks.append((chunk_ids, num_new))
        prev_end = end
        if end == n:
            break

    return chunks


# ---------------------------------------------------------------------------
# vLLM engine helpers
# ---------------------------------------------------------------------------

def build_llm(cfg: BenchmarkConfig, evict_method: str):
    """Instantiate a vLLM LLM with the desired eviction config."""
    from vllm import LLM
    from vllm.config import CacheConfig, PagedEvictConfig

    paged_evict_config = None
    if evict_method != "none":
        paged_evict_config = PagedEvictConfig(
            evict_method=evict_method,
            cache_budget=cfg.cache_budget,
            initial_blocks=cfg.initial_blocks,
            topk_blocks=cfg.topk_blocks,
            disable_evict_prefill=True,
        )

    llm = LLM(
        model=cfg.model,
        tensor_parallel_size=cfg.tensor_parallel_size,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        enable_prefix_caching=cfg.enable_prefix_caching,
        cache_config=CacheConfig(
            paged_evict_config=paged_evict_config,
        ) if paged_evict_config is not None else None,
        max_model_len=max(cfg.context_lengths) + cfg.max_new_tokens + 64,
    )
    return llm


def get_tokenizer(model: str):
    """Load a HuggingFace tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# ---------------------------------------------------------------------------
# Perplexity computation
# ---------------------------------------------------------------------------

def compute_log_probs_vllm(
    llm,
    prompt_token_ids: List[int],
    tokenizer,
) -> Optional[float]:
    """Compute the sum of log-probs for all tokens in the prompt using vLLM
    prompt-logprobs mode (one request, requesting logprobs for all tokens).

    Returns:
        Sum of log P(token_i | token_{<i}) for i in [1, len(prompt)],
        or None on error.
    """
    from vllm import SamplingParams

    if len(prompt_token_ids) < 2:
        return None

    # Request logprobs for every prompt token (prompt_logprobs=1 gives
    # P(token | context) for each prompt token except the very first)
    params = SamplingParams(
        max_tokens=1,
        prompt_logprobs=1,
        temperature=0.0,
    )
    try:
        outputs = llm.generate(
            prompts=None,
            sampling_params=params,
            prompt_token_ids=[prompt_token_ids],
        )
    except Exception as exc:
        print(f"  [WARN] vLLM generate failed: {exc}", file=sys.stderr)
        return None

    out = outputs[0]
    if out.prompt_logprobs is None:
        return None

    log_prob_sum = 0.0
    for pos_logprobs in out.prompt_logprobs:
        if pos_logprobs is None:
            continue
        # Each element is {token_id: Logprob(logprob=...)}
        for token_id, lp_obj in pos_logprobs.items():
            log_prob_sum += float(lp_obj.logprob)
            break  # Only care about the top-1 (sampled token) logprob

    return log_prob_sum


def eval_perplexity(
    llm,
    tokenizer,
    texts: List[str],
    context_length: int,
    max_samples: int,
) -> Tuple[float, int]:
    """Evaluate perplexity on ``texts`` using a sliding-window approach.

    Returns:
        (perplexity, total_scored_tokens)
    """
    total_nll = 0.0
    total_tokens = 0
    samples_seen = 0

    for text in texts:
        if samples_seen >= max_samples:
            break

        chunks = build_sliding_window_chunks(text, tokenizer, context_length)
        if not chunks:
            continue

        for chunk_ids, num_new in chunks:
            if len(chunk_ids) < 2:
                continue

            log_prob_sum = compute_log_probs_vllm(llm, chunk_ids, tokenizer)
            if log_prob_sum is None:
                continue

            # NLL over the *new* tokens (sliding window PPL)
            total_nll += -log_prob_sum
            total_tokens += max(num_new, 1)

        samples_seen += 1

    if total_tokens == 0:
        return float("inf"), 0

    avg_nll = total_nll / total_tokens
    ppl = math.exp(min(avg_nll, 20.0))  # clamp to avoid overflow
    return ppl, total_tokens


# ---------------------------------------------------------------------------
# Throughput / TTFT measurement
# ---------------------------------------------------------------------------

def eval_throughput_and_ttft(
    llm,
    tokenizer,
    texts: List[str],
    context_length: int,
    decode_tokens: int,
    max_samples: int,
) -> Tuple[float, float, int]:
    """Measure decode throughput and TTFT.

    Strategy:
      - Build prompts of exactly ``context_length`` tokens (truncated/padded).
      - Request ``decode_tokens`` new tokens from vLLM.
      - Measure wall-clock time.

    Returns:
        (throughput_tok_per_sec, ttft_sec, total_decode_tokens)
    """
    from vllm import SamplingParams

    # Build fixed-length prompts
    prompts_ids = []
    for text in texts:
        if len(prompts_ids) >= max_samples:
            break
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"][0].tolist()
        if len(ids) < 32:
            continue
        # Truncate or pad
        ids = ids[:context_length]
        if len(ids) < context_length:
            ids = ids + [tokenizer.pad_token_id] * (context_length - len(ids))
        prompts_ids.append(ids)

    if not prompts_ids:
        return 0.0, 0.0, 0

    params = SamplingParams(max_tokens=decode_tokens, temperature=1.0)

    # --- TTFT: single request ---
    t0 = time.perf_counter()
    _ = llm.generate(
        prompts=None,
        sampling_params=SamplingParams(max_tokens=1, temperature=1.0),
        prompt_token_ids=[prompts_ids[0]],
    )
    ttft = time.perf_counter() - t0

    # --- Throughput: all requests ---
    t_start = time.perf_counter()
    outputs = llm.generate(
        prompts=None,
        sampling_params=params,
        prompt_token_ids=prompts_ids,
    )
    t_end = time.perf_counter()

    total_new = sum(len(o.outputs[0].token_ids) for o in outputs)
    elapsed = t_end - t_start
    throughput = total_new / elapsed if elapsed > 0 else 0.0

    return throughput, ttft, total_new


# ---------------------------------------------------------------------------
# Compression ratio
# ---------------------------------------------------------------------------

def compute_compression_ratio(
    evict_method: str,
    context_length: int,
    cache_budget: int,
    block_size: int = 16,
) -> float:
    """Compute the theoretical token retention rate.

    For no eviction: always 1.0.
    Otherwise: min(cache_budget, context_length) / context_length.
    """
    if evict_method == "none":
        return 1.0
    retained = min(cache_budget, context_length)
    return retained / context_length


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------

def run_benchmark(cfg: BenchmarkConfig) -> List[EvalResult]:
    """Run the full benchmark over all methods × context lengths."""
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  Paged Eviction Benchmark")
    print(f"  Model:   {cfg.model}")
    print(f"  Methods: {cfg.methods}")
    print(f"  Context: {cfg.context_lengths}")
    print(f"  Budget:  {cfg.cache_budget}")
    print(f"{'='*70}\n")

    tokenizer = get_tokenizer(cfg.model)
    texts = load_wikitext2(cfg.dataset_split)
    print(f"Loaded {len(texts)} WikiText-2 articles ({cfg.dataset_split} split).\n")

    all_results: List[EvalResult] = []

    for method in cfg.methods:
        print(f"\n[Method: {method}]")
        print("-" * 50)

        # Build engine once per method (avoids reloading weights)
        try:
            llm = build_llm(cfg, evict_method=method)
        except Exception as exc:
            print(f"  ERROR building LLM: {exc}", file=sys.stderr)
            for ctx in cfg.context_lengths:
                all_results.append(EvalResult(
                    method=method,
                    context_length=ctx,
                    cache_budget=cfg.cache_budget,
                    perplexity=float("inf"),
                    throughput_tok_per_sec=0.0,
                    ttft_sec=0.0,
                    compression_ratio=compute_compression_ratio(
                        method, ctx, cfg.cache_budget
                    ),
                    num_samples=0,
                    total_decode_tokens=0,
                    total_time_sec=0.0,
                    error=str(exc),
                ))
            continue

        for ctx_len in cfg.context_lengths:
            print(f"  Context length: {ctx_len:5d} tokens ...", end=" ", flush=True)
            t_ctx = time.perf_counter()

            # --- Perplexity ---
            ppl, scored_toks = eval_perplexity(
                llm, tokenizer, texts, ctx_len, max_samples=cfg.num_samples
            )

            # --- Throughput & TTFT ---
            decode_len = 32  # decode 32 tokens per prompt for throughput
            tput, ttft, total_new = eval_throughput_and_ttft(
                llm, tokenizer, texts, ctx_len,
                decode_tokens=decode_len,
                max_samples=min(cfg.num_samples, 10),  # fewer for speed
            )

            comp = compute_compression_ratio(method, ctx_len, cfg.cache_budget)
            elapsed = time.perf_counter() - t_ctx

            result = EvalResult(
                method=method,
                context_length=ctx_len,
                cache_budget=cfg.cache_budget,
                perplexity=ppl,
                throughput_tok_per_sec=tput,
                ttft_sec=ttft,
                compression_ratio=comp,
                num_samples=cfg.num_samples,
                total_decode_tokens=total_new,
                total_time_sec=elapsed,
            )
            all_results.append(result)
            print(
                f"PPL={ppl:7.2f}  Tput={tput:7.1f} tok/s  "
                f"TTFT={ttft:.3f}s  Comp={comp:.2f}"
            )

        # Destroy engine to free GPU memory before next method
        del llm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary_table(results: List[EvalResult]) -> None:
    """Print a markdown-style summary table grouped by context length."""
    from collections import defaultdict

    by_ctx: Dict[int, List[EvalResult]] = defaultdict(list)
    for r in results:
        by_ctx[r.context_length].append(r)

    for ctx_len, rows in sorted(by_ctx.items()):
        print(f"\n### Context Length = {ctx_len} tokens\n")
        header = (
            f"{'Method':<20} {'PPL':>8} {'Tput(tok/s)':>12} "
            f"{'TTFT(s)':>8} {'Compression':>12}"
        )
        print(header)
        print("-" * len(header))
        for r in sorted(rows, key=lambda x: x.perplexity):
            err = f"  ERROR: {r.error}" if r.error else ""
            print(
                f"{r.method:<20} {r.perplexity:>8.2f} {r.throughput_tok_per_sec:>12.1f} "
                f"{r.ttft_sec:>8.4f} {r.compression_ratio:>12.3f}{err}"
            )


def save_results(results: List[EvalResult], output_dir: str) -> None:
    """Save results as JSON and a CSV summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = out / "results.json"
    with open(json_path, "w") as f:
        json.dump([r.as_dict() for r in results], f, indent=2)
    print(f"\nResults saved to {json_path}")

    # CSV
    csv_path = out / "results.csv"
    import csv
    with open(csv_path, "w", newline="") as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=list(results[0].as_dict().keys()))
            writer.writeheader()
            writer.writerows(r.as_dict() for r in results)
    print(f"CSV saved to {csv_path}")


def plot_results(results: List[EvalResult], output_dir: str) -> None:
    """Generate comparison plots if matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
    except ImportError:
        print("matplotlib not installed, skipping plots.")
        return

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    methods = sorted({r.method for r in results})
    ctx_lens = sorted({r.context_length for r in results})

    # Build lookup
    lookup: Dict[Tuple[str, int], EvalResult] = {}
    for r in results:
        lookup[(r.method, r.context_length)] = r

    metrics = [
        ("perplexity",             "Perplexity (lower is better)",       "ppl"),
        ("throughput_tok_per_sec", "Throughput (tokens/sec, higher is better)", "throughput"),
        ("ttft_sec",               "Time to First Token / s (lower is better)", "ttft"),
        ("compression_ratio",      "Compression Ratio (tokens retained)",  "compression"),
    ]

    colors = plt.cm.tab10.colors  # type: ignore[attr-defined]
    markers = ["o", "s", "^", "D", "v", "P"]

    for metric_key, title, fname in metrics:
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, method in enumerate(methods):
            xs, ys = [], []
            for ctx in ctx_lens:
                r = lookup.get((method, ctx))
                if r is not None and r.error is None:
                    xs.append(ctx)
                    ys.append(getattr(r, metric_key))
            if xs:
                ax.plot(
                    xs, ys,
                    label=method,
                    color=colors[i % len(colors)],
                    marker=markers[i % len(markers)],
                    linewidth=2,
                    markersize=7,
                )
        ax.set_xlabel("Context Length (tokens)", fontsize=12)
        ax.set_ylabel(title.split("(")[0].strip(), fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        plot_path = out / f"{fname}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Plot saved to {plot_path}")

    # Combined 2×2 figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.flatten()
    for ax, (metric_key, title, _) in zip(axes_flat, metrics):
        for i, method in enumerate(methods):
            xs, ys = [], []
            for ctx in ctx_lens:
                r = lookup.get((method, ctx))
                if r is not None and r.error is None:
                    xs.append(ctx)
                    ys.append(getattr(r, metric_key))
            if xs:
                ax.plot(
                    xs, ys,
                    label=method,
                    color=colors[i % len(colors)],
                    marker=markers[i % len(markers)],
                    linewidth=2,
                    markersize=6,
                )
        ax.set_xlabel("Context Length", fontsize=10)
        ax.set_ylabel(metric_key.replace("_", " "), fontsize=10)
        ax.set_title(title.split("(")[0].strip(), fontsize=11)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("KV-Cache Eviction Method Comparison — WikiText-2", fontsize=14, y=1.01)
    fig.tight_layout()
    combined_path = out / "combined.png"
    fig.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Combined plot saved to {combined_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate KV-cache eviction methods on WikiText-2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model",
        type=str,
        default="facebook/opt-1.3b",
        help="HuggingFace model ID or local path.",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=["none", "streamingLLM", "inverse_key_l2", "local", "global", "keydiff"],
        help=(
            "List of eviction methods to benchmark. "
            "Choices: none streamingLLM inverse_key_l2 local global keydiff"
        ),
    )
    p.add_argument(
        "--context-lengths",
        nargs="+",
        type=int,
        default=[512, 1024, 2048, 4096],
        help="Context lengths (in tokens) to evaluate.",
    )
    p.add_argument(
        "--cache-budget",
        type=int,
        default=512,
        help="KV-cache token budget for eviction methods.",
    )
    p.add_argument(
        "--initial-blocks",
        type=int,
        default=1,
        help="Number of leading (sink) blocks to always keep.",
    )
    p.add_argument(
        "--topk-blocks",
        type=int,
        default=3,
        help="Candidate window size for the 'local' method.",
    )
    p.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Number of WikiText-2 articles to evaluate per (method, context) pair.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="results/paged_eviction",
        help="Directory for JSON/CSV results and plots.",
    )
    p.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism.",
    )
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Fraction of GPU memory to use.",
    )
    p.add_argument(
        "--dataset-split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="WikiText-2 split to use.",
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating matplotlib plots.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = BenchmarkConfig(
        model=args.model,
        methods=args.methods,
        context_lengths=args.context_lengths,
        cache_budget=args.cache_budget,
        initial_blocks=args.initial_blocks,
        topk_blocks=args.topk_blocks,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dataset_split=args.dataset_split,
    )

    results = run_benchmark(cfg)

    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print_summary_table(results)

    save_results(results, cfg.output_dir)

    if not args.no_plots:
        plot_results(results, cfg.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
