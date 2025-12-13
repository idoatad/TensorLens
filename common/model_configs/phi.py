"""Phi model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_parallel",
    "ln_type": "ln",
    "mlp_type": "mlp",
    "activation": "gelu"
}

LAYER_PATHS = {
    "decoder": "model",
    "layers_collection": "layers",
    "ln1": "input_layernorm",
    "ln2": "input_layernorm",
    "attn": "self_attn",
    "attn_wv": "v_proj",
    "attn_wo": "dense",
    "mlp": "mlp",
    "mlp_inproj": "fc1",
    "mlp_outproj": "fc2",
    "final_ln": "final_layernorm",
    "lm_head": "lm_head",
}

OUT_POS = -1  # Output position index (-1 for last token in autoregressive models)

