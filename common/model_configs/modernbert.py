"""ModernBERT model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_serial",
    "ln_type": "ln",
    "mlp_type": "mlp",
    "activation": "gelu"
}

LAYER_PATHS = {
    "decoder": "model",
    "layers_collection": "layers",
    "ln1": "attn_norm",
    "ln2": "mlp_norm",
    "attn": "attn",
    "attn_qkv": "Wqkv",
    "attn_wo": "Wo",
    "mlp": "mlp",
    "mlp_inproj": "Wi",
    "mlp_outproj": "Wo",
    "final_ln": "final_norm",
    "lm_head": "lm_head",
}

OUT_POS = 0  # Output position index (0 for classification models)

