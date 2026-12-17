<div align="center">

# Invariant Atoms: Sparse Coordinates of Local Semantic Geometry in Language Model Representations

**ICLR 2027**

<!-- TODO: replace the links below with the real paper and OpenReview URLs -->
[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg)](https://openreview.net/forum?id=TODO)
[![arXiv](https://img.shields.io/badge/arXiv-TODO-b31b1b.svg)](https://arxiv.org/abs/TODO)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)

<img src="assets/overview.jpg" alt="Overview of the invariant-atom framework" width="90%">

</div>

---

This repository contains the official evaluation code, held-out data and trained checkpoints for the **Global** and **Local** invariant-atom frames from the paper, for **Llama-3.1-8B-Instruct** and **Qwen2.5-7B-Instruct**. You can use it to reproduce the paper's held-out results or to evaluate the frames on another causal language model.

## Contents

- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Arguments](#arguments)
- [Evaluation protocol](#evaluation-protocol)
- [Metrics](#metrics)
- [Citation](#citation)

## Repository structure

```
.
├── evaluate.py            # evaluation script
├── requirements.txt
├── assets/                # figures used in this README
├── data/
│   └── eval.json          # held-out split: 1,400 anchors, 16,581 SP and 13,997 SC variants
└── checkpoints/
    ├── llama/             # global.pt, local.pt
    └── qwen/              # global.pt, local.pt
```

**SP** = semantics-preserving variants (nuisance changes), **SC** = semantics-changing variants.

## Installation

```bash
git clone https://github.com/XinZhong-AI/InvariantAtoms.git
cd InvariantAtoms
pip install -r requirements.txt
```

The script uses a CUDA GPU if one is available, then Apple Silicon (MPS), then the CPU. Each model needs about **16 GB** of memory in float16.

**Model access.** Llama 3.1 is a gated model. Before the first run, request access on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and log in with an access token:

```bash
huggingface-cli login        # or: export HF_TOKEN=<your token>
```

Qwen2.5 needs no approval. Both models are downloaded automatically on the first run (about 16 GB each); set `HF_HOME` to choose where they are stored.

## Quick start

**Llama-3.1-8B-Instruct**

```bash
python evaluate.py \
    --model meta-llama/Llama-3.1-8B-Instruct --layer 16 --hidden-dim 4096 \
    --global-ckpt checkpoints/llama/global.pt \
    --local-ckpt  checkpoints/llama/local.pt
```

**Qwen2.5-7B-Instruct**

```bash
python evaluate.py \
    --model Qwen/Qwen2.5-7B-Instruct --layer 20 --hidden-dim 3584 \
    --global-ckpt checkpoints/qwen/global.pt \
    --local-ckpt  checkpoints/qwen/local.pt
```

**Other models.** The same script works for any causal language model: set `--model`, `--layer` and `--hidden-dim`, and provide checkpoints trained for that model.

## Arguments

| Argument | Description |
|---|---|
| `--model` | Hugging Face model id or local path |
| `--layer` | primary layer, as an index into `hidden_states` (0 = embeddings) |
| `--hidden-dim` | expected hidden size; the run stops on a mismatch |
| `--global-ckpt`, `--local-ckpt` | frame checkpoints (either can be omitted) |
| `--data` | evaluation data (default `data/eval.json`) |
| `--topk` | sparsity budget *k* (default 32) |
| `--dtype` | `float16` (default), `bfloat16` or `float32` |
| `--batch-size`, `--max-length` | extraction batch size (default 64) and token limit (default 64) |
| `--save-features`, `--features` | save extracted features, and reuse them to skip extraction |
| `--breakdown` | also print S/T per SC type and nuisance energy per SP style |
| `--output` | write full results (with standard deviations and counts) to a JSON file |
| `--device` | `cuda`, `mps` or `cpu` |

## Evaluation protocol

- `data/eval.json` contains the **odd-indexed** SP and SC variants of every anchor, which form the held-out split. The even-indexed variants were used for training.
- Per-dimension standardization statistics ($\mu$, $\sigma$) are computed from the evaluation data provided here.
- For the Local frame, $A(x)$ is computed from the anchor and used for all projections in its group.

## Metrics

For an anchor representation $z$, a held-out SC variant gives $\Delta z_{\text{sem}} = z_{\text{sc}} - z$, and a held-out SP variant gives $\Delta z_{\text{nui}} = z_{\text{sp}} - z$. The sparse code is $\alpha = \mathrm{TopK}(W\,\Delta z_{\text{sem}} + b,\ k)$. All metrics are averaged over held-out SC samples.

| Metric | Definition | Better |
|---|---|---|
| $E_{\text{rec}}$ | $\lVert \Delta z_{\text{sem}} - A\alpha \rVert \,/\, \lVert \Delta z_{\text{sem}} \rVert$ | lower |
| Cos | $\cos(\Delta z_{\text{sem}},\ A\alpha)$ | higher |
| S/T | $\lVert A^\top \Delta z_{\text{sem}} \rVert^2$ divided by the mean $\lVert A^\top \Delta z_{\text{nui}} \rVert^2$ over the held-out SP variants of the same anchor | higher |
| $D_{\text{coord}}$ | mean over the first $\min(5, M)$ held-out SP variants of $\lVert A^\top(z_{\text{sc}} - z) - A^\top(z_{\text{sc}} - z_{\text{sp}}) \rVert^2 \,/\, \lVert A^\top(z_{\text{sc}} - z) \rVert^2$ | lower |
| EffNum | $\left(\sum_j \lvert\alpha_j\rvert\right)^2 / \sum_j \alpha_j^2$ | — |

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{ahtesham2027invariantatoms,
  title     = {Invariant Atoms: Sparse Coordinates of Local Semantic Geometry in Language Model Representations},
  author    = {Ahtesham, Muhammad and Zhong, Xin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Contact

For questions, please open an issue in this repository.
