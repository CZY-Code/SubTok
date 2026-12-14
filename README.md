# SubTok: Subspace-Aware Token Compression with Low-Rank Approximation Guarantee for Video Large Language Models

> Code release for anonymous peer review.

## Introduction

We presented **SubTok**, a training-free, plug-and-play token compression framework that substantially reduces inference cost while preserving understanding performance. By selecting tokens based on their contributions to the intrinsic representational subspace, SubTok avoids attention maps, query tokens, and heuristic merging, making it compatible with FlashAttention and multi-turn dialogue.

SubTok performs event-aware video segmentation followed by subspace-aware token selection. It groups multi-head visual features and uses greedy column subset selection with head-wise voting to retain tokens that best preserve the representational subspace. The current implementation supports **LLaVA-OneVision**, **LLaVA-Video** and **Qwen2.5-VL**.

## Installation

We recommend Python 3.10 and a CUDA-capable GPU.

```bash
conda create -n subtok python=3.10 -y
conda activate subtok
pip install --upgrade pip

# Install the LLaVA-OneVision backbone.
cd LLaVA-NeXT
pip install -e .
cd ..

# Install evaluation and runtime dependencies.
pip install -r requirements.txt
pip install fast-pytorch-kmeans
pip install flash-attn --no-build-isolation
```

Please run all commands below from the repository root so that the local `sketching` and `lmms_eval` packages are discoverable.

## Quick Start

The default demo uses `lmms-lab/llava-onevision-qwen2-7b-ov` and the example video at `LLaVA-NeXT/docs/jobs.mp4`.

```bash
export WRAPPER=sketching
export RETAIN_RATIO=0.20
export VERSION=V6
export SKETCH_TOPK=2
export EVENT_LEVEL=True
export T=0.5
export M=6

CUDA_VISIBLE_DEVICES=0 python example.py
```

`RETAIN_RATIO` controls the fraction of visual tokens retained after compression. Model paths, video paths, and prompts can be changed directly in `example.py`.

## Evaluation

We use the local [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) implementation. Ready-to-run LLaVA-OneVision scripts are provided for Video-MME, MVBench, EgoSchema, and LongVideoBench:

```bash
bash scripts/llava-ov/eval_videomme.sh
bash scripts/llava-ov/eval_mvbench.sh
bash scripts/llava-ov/eval_egoschema.sh
bash scripts/llava-ov/eval_longvideobench.sh
```

For native Qwen2.5-VL evaluation:

```bash
bash scripts/qwen/eval_all_multi.sh
```

Adjust `CUDA_VISIBLE_DEVICES`, `--num_processes`, model paths, and dataset paths according to the local environment. Benchmark data should follow the corresponding `lmms-eval` task instructions.

## Acknowledgements

This repository is built upon [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), and [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). We thank the authors for their open-source contributions.

