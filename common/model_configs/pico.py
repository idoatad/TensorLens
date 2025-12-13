"""Pico model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_serial",
    "ln_type": "rms",
    "mlp_type": "mlp_swiglu",
    "activation": "silu"
}

LAYER_PATHS = {
    "decoder": "pico_decoder",
    "layers_collection": "layers",
    "ln1": "attention_norm",
    "ln2": "swiglu_norm",
    "attn": "attention",
    "attn_wv": "v_proj",
    "attn_wo": "o_proj",
    "mlp": "swiglu",
    "mlp_inproj": "w_0",
    "mlp_gate_proj": "w_1",
    "mlp_outproj": "w_2",
    "final_ln": "output_norm",
    "lm_head": "lm_head",
}

OUT_POS = -1  # Output position index (-1 for last token in autoregressive models)

