# Adding New Models to TensorLens

This guide explains how to add support for new transformer models in TensorLens.

## Overview

Adding a new model requires three steps:

1. **Create a model config file** in `common/model_configs/`
2. **Add model name detection** in `tensorlens.py`
3. **Verify hooks work correctly** by running the forward pass test

---

## Step 1: Create a Model Config File

Create a new Python file in `common/model_configs/` named after your model (e.g., `my_model.py`).

The file must export three variables:

### `ARCHITECTURE` Dictionary

Describes the model's architectural properties:

```python
ARCHITECTURE = {
    "architecture": "pre_ln_serial",  # or "post_ln_serial", "pre_ln_parallel"
    "ln_type": "ln",                  # or "rms" for RMSNorm
    "mlp_type": "mlp",                # or "mlp_swiglu" for gated MLPs
    "activation": "gelu"              # or "relu", "silu"
}
```

#### Architecture Types

| Type | Description | Examples |
|------|-------------|----------|
| `pre_ln_serial` | LayerNorm before each sub-layer, attention then MLP | GPT-2, OPT, LLaMA, DeiT |
| `post_ln_serial` | LayerNorm after each sub-layer | BERT |
| `pre_ln_parallel` | LayerNorm before, attention and MLP in parallel | GPT-NeoX, Pythia |

#### LayerNorm Types

| Type | Description | Examples |
|------|-------------|----------|
| `ln` | Standard LayerNorm | BERT, GPT-2, OPT |
| `rms` | RMSNorm (no centering) | LLaMA, Gemma |

#### MLP Types

| Type | Description | Examples |
|------|-------------|----------|
| `mlp` | Standard MLP (FC → activation → FC) | BERT, GPT-2, OPT |
| `mlp_swiglu` | Gated MLP with SwiGLU | LLaMA, Gemma |

### `LAYER_PATHS` Dictionary

Maps component names to their paths in the model's module hierarchy:

```python
LAYER_PATHS = {
    # Decoder/encoder container (optional, depends on model structure)
    "decoder": "model.decoder",           # Path to the decoder/encoder module
    
    # Layer collection
    "layers_collection": "layers",        # Name of the layers list/module
    
    # Layer normalization
    "ln1": "self_attn_layer_norm",        # First LN in each layer
    "ln2": "final_layer_norm",            # Second LN in each layer
    "final_ln": "final_layer_norm",       # Final LN after all layers (if any)
    
    # Attention
    "attn": "self_attn",                  # Attention module
    "attn_wv": "v_proj",                  # Value projection
    "attn_wo": "out_proj",                # Output projection
    
    # MLP
    "mlp_inproj": "fc1",                  # MLP input projection
    "mlp_outproj": "fc2",                 # MLP output projection
    # For gated MLPs (mlp_swiglu):
    "mlp": "mlp",                         # MLP container module
    "mlp_gate_proj": "up_proj",           # Gate projection
    
    # Head
    "lm_head": "lm_head",                 # Language model head / classifier
}
```

### `OUT_POS` Integer

The output position to use for relevance computation:

```python
OUT_POS = -1   # For autoregressive LLMs (last token)
OUT_POS = 0    # For classification models (CLS token)
```

---

## Step 2: Add Model Name Detection

In `common/tensorlens.py`, add your model to the `modelpath2name()` method:

```python
def modelpath2name(self, model_path: str):
    model_path = model_path.lower()
    # ... existing model checks ...
    
    # Add your model detection
    if "my_model" in model_path:
        return "my_model"
    
    # ... rest of method ...
```

If your model uses a non-standard model class (not `AutoModelForCausalLM`), also update the `__init__` method:

```python
def __init__(self, model_path: str, device: str, dtype: torch.dtype):
    self.model_name = self.modelpath2name(model_path)
    
    # Add special handling for your model if needed
    if self.model_name == "my_model":
        model = MySpecialModelClass.from_pretrained(model_path, ...)
    elif self.model_name in ["bert", "roberta", "modernbert"]:
        model = AutoModelForSequenceClassification.from_pretrained(...)
    # ... etc
```

---

## Step 3: Verify with Forward Pass Test

Run the forward pass correctness test to verify everything works:

```python
from common.tensorlens import TensorLens
import torch

# Load your model
lens = TensorLens('path/to/my_model', device='cuda', dtype=torch.float32)

# Create sample input
input_ids = lens.tokenizer('Hello world', return_tensors='pt').input_ids.to('cuda')

# Run the test
lens.test_tensor_forwardpass_correctness(input_ids)
```

### Expected Output

All differences should be very small (< 1e-4):

```
max abs diff jacobian and T: 1.1920928955078125e-06
max abs diff last hidden state and tensor last hidden state: 2.384185791015625e-05
max abs diff logits and tensor logits: 3.814697265625e-05
```

### Troubleshooting Large Differences

If you see large differences:

1. **Check layer paths**: Print the model structure to verify paths:
   ```python
   print(lens.model)
   ```

2. **Check hook registration**: Verify hooks are capturing values:
   ```python
   from common import register_hooks
   print(register_hooks.HOOKED_VALUES.keys())
   ```

3. **Check architecture type**: Ensure `pre_ln` vs `post_ln` is correct for your model

4. **Check final LayerNorm**: Some models (like DeiT) have a final LN that needs special handling

---

## Complete Example: Adding a New Model

Here's a complete example for adding a hypothetical "MyTransformer" model:

### 1. Create `common/model_configs/my_transformer.py`

```python
"""MyTransformer model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_serial",
    "ln_type": "rms",
    "mlp_type": "mlp_swiglu",
    "activation": "silu"
}

LAYER_PATHS = {
    "decoder": "transformer",
    "layers_collection": "layers",
    "ln1": "attention_norm",
    "ln2": "ffn_norm",
    "attn": "self_attn",
    "attn_wv": "v_proj",
    "attn_wo": "o_proj",
    "mlp": "feed_forward",
    "mlp_inproj": "w1",
    "mlp_gate_proj": "w3",
    "mlp_outproj": "w2",
    "final_ln": "norm",
    "lm_head": "output",
}

OUT_POS = -1
```

### 2. Update `tensorlens.py`

```python
def modelpath2name(self, model_path: str):
    model_path = model_path.lower()
    # ... existing checks ...
    if "mytransformer" in model_path:
        return "my_transformer"
    # ...
```

### 3. Test

```python
lens = TensorLens('org/mytransformer-7b', device='cuda', dtype=torch.float32)
input_ids = lens.tokenizer('Test input', return_tensors='pt').input_ids.to('cuda')
lens.test_tensor_forwardpass_correctness(input_ids)
```

---

## Reference: Existing Model Configs

| Model | Architecture | LN Type | MLP Type | OUT_POS |
|-------|-------------|---------|----------|---------|
| BERT | post_ln_serial | ln | mlp | 0 |
| RoBERTa | post_ln_serial | ln | mlp | 0 |
| OPT | pre_ln_serial | ln | mlp | -1 |
| LLaMA | pre_ln_serial | rms | mlp_swiglu | -1 |
| Gemma | pre_ln_serial | rms | mlp_swiglu | -1 |
| GPT-NeoX/Pythia | pre_ln_parallel | ln | mlp | -1 |
| DeiT/ViT | pre_ln_serial | ln | mlp | 0 |
| Phi | pre_ln_parallel | ln | mlp | -1 |
| Qwen | pre_ln_serial | rms | mlp_swiglu | -1 |

---

## ⚠️ Important: Non-Standard Architectures

The model wrapper (`common/model_wrapper.py`) implements the linearized forward pass for standard transformer architectures. **If your model has a significantly different architecture**, you may need to modify the model wrapper.

Examples of architectural differences that require wrapper modifications:

| Difference | Example | What to Modify |
|------------|---------|----------------|
| **Novel attention mechanism** | Sliding window, sparse attention | `TransformerBlockWrapper` attention handling |
| **Different residual connections** | Cross-layer residuals | `ModelWrapper.forward()` residual logic |
| **Custom normalization** | New norm types beyond LN/RMS | Add new normalization linearization |
| **Non-standard MLP structure** | MoE (Mixture of Experts) | `TransformerBlockWrapper` MLP handling |
| **Additional sub-layers** | Extra projections, adapters | Add corresponding linearized modules |
| **Pooling layers** | Special poolers (like BERT) | Add pooler module (see `PoolerModule`) |

### When Wrapper Modifications Are Needed

If after correctly setting up the config and hooks, you still see large differences in `test_tensor_forwardpass_correctness()`, the model likely has architectural components not covered by the current wrapper implementation.

**Steps to diagnose:**
1. Compare your model's forward pass with supported models
2. Identify which operations differ
3. Add linearized versions of those operations to `model_wrapper.py`

The key principle is that **all operations must be linearized** (expressed as `output = W @ input + bias`) for the tensor decomposition to work correctly.

---

## Tips

- **Finding layer paths**: Use `print(model)` to see the full module hierarchy
- **Attention weights**: The hook system automatically finds attention weights from the attention module output
- **GQA support**: Models with grouped-query attention (like LLaMA) are automatically handled via `num_kv_heads` config extraction
- **Model dimensions**: The system automatically extracts `d_model`, `num_layers`, `num_heads`, etc. from the model config using common attribute names

