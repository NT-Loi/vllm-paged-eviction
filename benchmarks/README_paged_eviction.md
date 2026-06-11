# Paged Eviction Benchmark — WikiText-2 Evaluation

Evaluate and compare five KV-cache eviction strategies on the WikiText-2 dataset using vLLM V1.

## Eviction Methods

| ID | Paper | Mechanism |
|----|-------|-----------|
| `none` | — | **Full Cache** — no eviction (baseline) |
| `streamingLLM` | Xiao et al., 2023 | Keep first `initial_blocks` sink tokens + last block only |
| `inverse_key_l2` | Devoto et al., 2024 | Score by `1/(‖key‖₂ + ε)`; evict tokens with largest key norms |
| `local` | EACL 2026 | Value L2-norm block scoring within a sliding `topk_blocks` candidate window |
| `global` | EACL 2026 | Value L2-norm block scoring across **all** evictable blocks |
| `keydiff` | Park et al., NeurIPS 2025 | Evict blocks most *similar* to the mean key anchor (`−cos(k, mean_k)`) |

## Metrics

| Metric | Description |
|--------|-------------|
| **Perplexity** | Sliding-window NLL on WikiText-2 test set. Lower is better. |
| **Throughput** | Decode throughput in tokens per second. Higher is better. |
| **TTFT** | Time to first token in seconds. Lower is better. |
| **Compression Ratio** | Fraction of KV tokens retained: `min(budget, ctx_len) / ctx_len`. |

---

## Prerequisites

### 1. Install vLLM (with paged eviction patches applied)

```bash
cd /path/to/DAIR_BOS/vllm
pip install -e ".[dev]"
```

### 2. Install benchmark dependencies

```bash
pip install datasets transformers matplotlib
```

### 3. (Optional) HuggingFace model access

For gated models (e.g., Llama 3), set your token:

```bash
huggingface-cli login
# or
export HUGGING_FACE_HUB_TOKEN=hf_...
```

---

## Quick Start

```bash
cd /path/to/DAIR_BOS/vllm

python3 benchmarks/paged_eviction_eval.py \
    --model facebook/opt-1.3b \
    --methods none streamingLLM keydiff \
    --context-lengths 256 512 \
    --cache-budget 256 \
    --num-samples 5 \
    --output-dir results/quick_test
```

Expected runtime: ~5–10 minutes on a single A100.

---

## Full Benchmark

```bash
python3 benchmarks/paged_eviction_eval.py \
    --model meta-llama/Meta-Llama-3-8B \
    --methods none streamingLLM inverse_key_l2 local global keydiff \
    --context-lengths 512 1024 2048 4096 \
    --cache-budget 512 \
    --initial-blocks 1 \
    --topk-blocks 3 \
    --num-samples 50 \
    --output-dir results/paged_eviction \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90
```

Expected runtime: 2–4 hours on a single A100 depending on model and sample count.

---

## CLI Reference

```
usage: paged_eviction_eval.py [-h]
    [--model MODEL]
    [--methods METHOD [METHOD ...]]
    [--context-lengths LEN [LEN ...]]
    [--cache-budget TOKENS]
    [--initial-blocks N]
    [--topk-blocks N]
    [--num-samples N]
    [--output-dir DIR]
    [--tensor-parallel-size N]
    [--gpu-memory-utilization F]
    [--dataset-split {train,validation,test}]
    [--no-plots]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `facebook/opt-1.3b` | HuggingFace model ID or local path |
| `--methods` | all 6 methods | Space-separated list of eviction method IDs |
| `--context-lengths` | `512 1024 2048 4096` | Context window sizes to sweep |
| `--cache-budget` | `512` | Max KV tokens to retain per request |
| `--initial-blocks` | `1` | Leading sink blocks always kept (StreamingLLM / PagedEviction) |
| `--topk-blocks` | `3` | Candidate window for `local` method |
| `--num-samples` | `50` | WikiText-2 articles per (method × context) evaluation |
| `--output-dir` | `results/paged_eviction` | Directory for results JSON, CSV, and plots |
| `--tensor-parallel-size` | `1` | Number of GPUs for tensor parallelism |
| `--gpu-memory-utilization` | `0.90` | Fraction of GPU VRAM to use |
| `--dataset-split` | `test` | WikiText-2 split: `train`, `validation`, or `test` |
| `--no-plots` | off | Skip matplotlib plot generation |

---

## Configuring Eviction in Your Own Code

```python
from vllm import LLM, SamplingParams
from vllm.config import CacheConfig, PagedEvictConfig

llm = LLM(
    model="meta-llama/Meta-Llama-3-8B",
    cache_config=CacheConfig(
        paged_evict_config=PagedEvictConfig(
            evict_method="keydiff",   # one of: none, streamingLLM,
                                      #   inverse_key_l2, local, global, keydiff
            cache_budget=512,         # max KV tokens to keep per request
            initial_blocks=1,         # sink blocks (always kept)
            topk_blocks=3,            # for 'local' only
            disable_evict_prefill=True,  # recommended default
        )
    ),
)

outputs = llm.generate(
    ["Your long prompt here..."],
    SamplingParams(max_tokens=128),
)
print(outputs[0].outputs[0].text)
```

### PagedEvictConfig Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `evict_method` | `"none"` | Eviction strategy ID (see table above) |
| `cache_budget` | `512` | Maximum KV tokens per request (must be ≥ 3 × block_size) |
| `initial_blocks` | `1` | Number of leading blocks treated as attention sinks |
| `topk_blocks` | `3` | Window size for `local` method (must be > 1) |
| `disable_evict_prefill` | `True` | If `True`, only decode-phase eviction runs (recommended) |

---

## Output Files

After a run, `--output-dir` contains:

```
results/paged_eviction/
├── results.json          # Full results for every (method, context_length)
├── results.csv           # Same data in CSV format
├── ppl.png               # Perplexity vs. context length
├── throughput.png        # Throughput vs. context length
├── ttft.png              # TTFT vs. context length
├── compression.png       # Compression ratio vs. context length
└── combined.png          # 2×2 combined figure
```

### Example JSON entry

```json
{
  "method": "keydiff",
  "context_length": 2048,
  "cache_budget": 512,
  "perplexity": 14.73,
  "throughput_tok_per_sec": 1842.5,
  "ttft_sec": 0.0412,
  "compression_ratio": 0.25,
  "num_samples": 50,
  "total_decode_tokens": 3200,
  "total_time_sec": 187.4,
  "error": null
}
```

---

## Reproducing Paper Results

To reproduce the EACL 2026 PagedEviction comparisons:

```bash
python3 benchmarks/paged_eviction_eval.py \
    --model meta-llama/Meta-Llama-3-8B \
    --methods none streamingLLM inverse_key_l2 local global keydiff \
    --context-lengths 512 1024 2048 4096 8192 \
    --cache-budget 512 \
    --initial-blocks 1 \
    --topk-blocks 3 \
    --num-samples 100 \
    --dataset-split test \
    --output-dir results/paper_reproduction
```

> **Note:** The EACL 2026 paper uses Llama-2-7B and reports results on
> WikiText-2 test perplexity. Use `--model meta-llama/Llama-2-7b-hf` for
> a direct comparison.

---

## Troubleshooting

### CUDA Out of Memory

Lower the GPU memory utilization or reduce `--num-samples` and `--cache-budget`:

```bash
--gpu-memory-utilization 0.80 --cache-budget 256
```

### Model download is slow

Pre-download the model with `huggingface-cli`:

```bash
huggingface-cli download meta-llama/Meta-Llama-3-8B
```

### WikiText-2 download fails

The `datasets` library downloads WikiText-2 automatically on first run.
If you are offline, manually place the dataset files and point to a local path:

```bash
python3 -c "from datasets import load_dataset; load_dataset('wikitext', 'wikitext-2-raw-v1')"
```

### `vllm.config.PagedEvictConfig` not found

Make sure you have installed the patched vLLM from this repo:

```bash
cd /path/to/DAIR_BOS/vllm && pip install -e ".[dev]" --force-reinstall
```

---

## Project Structure

```
vllm/
├── config/
│   └── cache.py                      ← PagedEvictConfig + CacheConfig.paged_evict_config
├── v1/
│   ├── attention/
│   │   ├── kv_eviction.py            ← KVCachePruner, BlockEvictionTracker (all 5 methods)
│   │   └── backends/
│   │       └── flash_attn.py         ← scoring hook after reshape_and_cache_flash
│   ├── core/
│   │   ├── kv_cache_manager.py       ← evict_request_blocks()
│   │   └── kv_cache_coordinator.py   ← removes blocks from req_to_blocks + frees to pool
│   ├── outputs.py                    ← ModelRunnerOutput.blocks_to_evict
│   └── worker/
│       └── gpu_model_runner.py       ← tracker init, step-meta, eviction dispatch
benchmarks/
└── paged_eviction_eval.py            ← this benchmark script
```

---

## Citation

If you use this benchmark in your research, please cite:

**PagedEviction (EACL 2026)**
```bibtex
@inproceedings{pagedEviction2026,
  title     = {Paged Eviction for Efficient KV Cache Management in LLM Inference},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2026},
  year      = {2026},
}
```

**StreamingLLM (Xiao et al., 2023)**
```bibtex
@article{xiao2023streamingllm,
  title   = {Efficient Streaming Language Models with Attention Sinks},
  author  = {Xiao, Guangxuan and others},
  journal = {arXiv preprint arXiv:2309.17453},
  year    = {2023},
}
```

**Inverse Key L2-Norm (Devoto et al., 2024)**
```bibtex
@article{devoto2024simpleeffectivel2normbasedkv,
  title   = {A Simple and Effective L2 Norm-Based Strategy for KV Cache Compression},
  author  = {Devoto, Alessio and others},
  journal = {arXiv preprint arXiv:2406.11430},
  year    = {2024},
}
```

**KeyDiff (Park et al., NeurIPS 2025)**
```bibtex
@inproceedings{park2025keydiff,
  title     = {KeyDiff: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference},
  author    = {Park, Junyoung and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
}
```
