# TensorLens: End-to-End Transformer Analysis via High-Order Attention Tensors

> Official PyTorch implementation for *TensorLens: End-to-End Transformer Analysis via High-Order Attention Tensors* [ACL 2026]

TensorLens reformulates entire transformer models as **single, input-dependent linear operators** expressed through high-order attention tensors. Unlike prior methods that analyze individual attention heads or layers, our tensor jointly encodes attention, FFNs, activations, normalizations, and residual connections—providing a theoretically grounded and complete linear representation of the model's computation.

 This repo contains tools to extract these tensors and compute input-to-output relevance scores for both language and vision transformers.

📄 **Paper:** [arxiv](https://arxiv.org/abs/2601.17958) <!-- TODO: Add paper link -->

<p align="center">
  <img src="TensorLens.png" width="600"/>
</p>

## Setup

```bash
git clone https://github.com/idoatad/TensorLens.git && cd TensorLens
uv venv && source .venv/bin/activate
uv sync
```

> Requires Python 3.8+ and [uv](https://github.com/astral-sh/uv). Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`

## Running the Demo

-  demo_notebook.ipynb contains:
   - Instructions on how to extract the model Tensors given a model and an input.
   - Demonstration of how to compute the relevance of the input to the output using the Tensors, and the baseline methods, for both text and image models.

## Supported Model Families

- Language decoder only models:
  - facebook/opt
  - EleutherAI/pythia
  - microsoft/Phi-1.5
  - meta-llama/Llama
- Language encoder models:
  - BERT
  - RoBERTa
- Image models:
  - ViT

- To add support for additional models, follow the instructions in [docs/ADDING_MODELS.md](docs/ADDING_MODELS.md)


