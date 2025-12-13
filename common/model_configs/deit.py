# """DeiT model configuration."""

# ARCHITECTURE = {
#     "architecture": "pre_ln_serial",
#     "ln_type": "ln",
#     "mlp_type": "mlp",
#     "activation": "gelu"
# }

# LAYER_PATHS = {
#     "layers_collection": "blocks",
#     "ln1": "norm1",
#     "ln2": "norm2",
#     "attn": "attn",
#     "attn_wv": "v_proj",
#     "attn_wo": "proj",
#     "mlp": "mlp",
#     "mlp_inproj": "fc1",
#     "mlp_outproj": "fc2",
#     "final_ln": "norm",
#     "lm_head": "head",  # DeiT uses head for classification
# }

# OUT_POS = 0  # Output position index (0 for classification models)

"""DeiT model configuration."""

ARCHITECTURE = {
    "architecture": "pre_ln_serial",
    "ln_type": "ln",
    "mlp_type": "mlp",
    "activation": "gelu"
}

LAYER_PATHS = {
    "layers_collection": "vit.encoder.layer",
    "ln1": "layernorm_before",
    "ln2": "layernorm_after",
    "attn": "attention.attention",
    "attn_wv": "value",
    "attn_wo": "attention.output.dense",
    # "mlp": "mlp",
    "mlp_inproj": "intermediate.dense",
    "mlp_outproj": "output.dense",
    "final_ln": "vit.layernorm",
    "lm_head": "classifier",  # DeiT uses head for classification
}

OUT_POS = 0  # Output position index (0 for classification models)


