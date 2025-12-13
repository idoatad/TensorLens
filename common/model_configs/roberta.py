"""BERT model configuration."""

ARCHITECTURE = {
    "architecture": "post_ln_serial",
    "ln_type": "ln",
    "mlp_type": "mlp",
    "activation": "gelu"
}

LAYER_PATHS = {
    "decoder": "roberta.encoder",
    "layers_collection": "layer",
    "ln1": "attention.output.LayerNorm",
    "ln2": "output.LayerNorm",
    "attn": "attention",
    "attn_wv": "self.value",
    "attn_wo": "output.dense",
    "mlp_inproj": "intermediate.dense",
    "mlp_outproj": "output.dense",
    "lm_head": "classifier",  # BERT uses cls.predictions.decoder for masked LM
}

OUT_POS = 0  # Output position index (0 for classification models)

