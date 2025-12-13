"""Gemma model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_serial",
    "ln_type": "rms",
    "mlp_type": "mlp_swiglu",
    "activation": "gelu"
}

LAYER_PATHS = {
    "decoder": "model",
    "layers_collection": "layers",
    "ln1": "input_layernorm",
    "ln2": "pre_feedforward_layernorm",
    "post_attention_layernorm": "post_attention_layernorm",
    "post_feedforward_layernorm": "post_feedforward_layernorm",
    "attn": "self_attn",
    "attn_wv": "v_proj",
    "attn_wo": "o_proj",
    "mlp": "mlp",
    "mlp_inproj": "gate_proj",
    "mlp_gate_proj": "up_proj",
    "mlp_outproj": "down_proj",
    "final_ln": "norm",
    "lm_head": "lm_head",
}

OUT_POS = -1  # Output position index (-1 for last token in autoregressive models)

