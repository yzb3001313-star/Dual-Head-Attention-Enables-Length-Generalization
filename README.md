# Dual-Head Attention Enables Length Generalization

An 883K-parameter Transformer trained on 1-6 digit multiplication achieves **80.6% exact-match accuracy on 7-10 digit unseen operands** — a task where standard Transformers score near zero. No scratchpad, no modified positional encoding.

## Quick Start

```bash
pip install torch
python V02_方案四_对偶头分叉.py
```

Runs 5 experiments end-to-end: sanity check → addition → multiplication → ablation variants. Results print to console and save to `V02_方案四_报告.txt`.

## Core Idea

Standard attention = dot-product similarity (cosine). We add **sine heads** with Gram-Schmidt orthogonalized queries that attend to structural patterns — not content similarity. The two pathways fuse via a learned per-layer weight α.

## File

| File | Description |
|------|-------------|
| `V02_方案四_对偶头分叉.py` | Complete self-contained implementation (training + evaluation + analysis) |
| `requirements.txt` | Dependencies |

## Hardware

Single NVIDIA RTX A5000 (24 GB). Full 500K/20ep training runs ~2 hours.

## Citation

```bibtex
@article{yan2026dualhead,
  title={Dual-Head Attention Enables Length Generalization in Transformer Multiplication},
  author={Yan, Tianshi},
  year={2026},
}
```
