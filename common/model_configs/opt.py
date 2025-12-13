"""OPT model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_serial",
    "ln_type": "ln",
    "mlp_type": "mlp",
    "activation": "relu"
}

LAYER_PATHS = {
    "decoder": "model.decoder",
    "layers_collection": "layers",
    "ln1": "self_attn_layer_norm",
    "ln2": "final_layer_norm",
    "attn": "self_attn",
    "attn_wv": "v_proj",
    "attn_wo": "out_proj",
    "mlp_inproj": "fc1",
    "mlp_outproj": "fc2",
    "final_ln": "final_layer_norm",
    "lm_head": "lm_head",
}

OUT_POS = -1  # Output position index (-1 for last token in autoregressive models)

