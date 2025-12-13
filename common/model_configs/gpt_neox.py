"""GPT-NeoX model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_parallel",
    "ln_type": "ln",
    "mlp_type": "mlp",
    "activation": "gelu"
}

LAYER_PATHS = {
    "decoder": "gpt_neox",
    "layers_collection": "layers",
    "ln1": "input_layernorm",
    "ln2": "post_attention_layernorm",
    "attn": "attention",
    "attn_qkv": "query_key_value",
    "attn_wo": "dense",
    "mlp": "mlp",
    "mlp_inproj": "dense_h_to_4h",
    "mlp_outproj": "dense_4h_to_h",
    "final_ln": "final_layer_norm",
    "lm_head": "embed_out",  # GPT-NeoX uses embed_out
}

OUT_POS = -1  # Output position index (-1 for last token in autoregressive models)

