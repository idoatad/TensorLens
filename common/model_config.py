"""
Model configuration definitions.

This module provides a centralized location for all model configurations.
Each model's architecture settings and layer paths are defined in separate
files in the model_configs/ directory, making it easy to add new models.

To add a new model:
1. Create a new file in model_configs/ directory (e.g., model_configs/my_model.py)
2. Export ARCHITECTURE and LAYER_PATHS dictionaries
3. The config will be automatically loaded and available in MODEL_CONFIGS
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Union
from transformers import AutoConfig


# ============================================================================
# UTILITY FUNCTIONS FOR NORMALIZING MODEL CONFIGURATIONS
# ============================================================================

# Mapping of attribute name variations across different model architectures
ATTRIBUTE_MAPPINGS = {
    "d_model": ["hidden_size", "d_model", "embed_dim"],
    "num_layers": ["num_hidden_layers", "n_layers", "depth"],
    "num_heads": ["num_attention_heads", "attention_n_heads", "num_heads"],
    "num_kv_heads": ["num_key_value_heads", "attention_n_kv_heads"],
    "d_mlp": ["intermediate_size"],
}


def _get_config_from_model(model, model_path: str):
    """Get config object from model, handling different model structures."""
    # Most models have config at model.config
    if hasattr(model, 'config'):
        return model.config
    
    # Some models have config at model.model.config (e.g., OPT, LLaMA, Phi)
    if hasattr(model, 'model') and hasattr(model.model, 'config'):
        return model.model.config
    
    # DeiT doesn't have a standard config, return the model itself
    if hasattr(model, 'embed_dim'):
        return model
    
    raise ValueError(f"Could not find config in model from path: {model_path}")


def _get_attr(
    config_source: Any, 
    attr_names: list, 
    default: Optional[Any] = None,
    model: Optional[Any] = None
) -> Any:
    """
    Try to get an attribute from config_source using multiple possible names.
    
    Args:
        config_source: The config object or model to search
        attr_names: List of possible attribute names to try
        default: Default value if attribute not found
        model: Optional model instance for special cases (e.g., DeiT)
        
    Returns:
        The attribute value, or default if not found
    """
    # Special handling for DeiT which uses model attributes directly
    if model is not None and hasattr(model, 'embed_dim'):
        # DeiT special cases
        if 'embed_dim' in attr_names:
            return model.embed_dim
        if 'depth' in attr_names:
            return model.depth
        if 'num_heads' in attr_names:
            return model.num_heads
    
    # Try each attribute name
    for attr_name in attr_names:
        if hasattr(config_source, attr_name):
            value = getattr(config_source, attr_name)
            if value is not None:
                return value
    
    # If not found and default is provided, return default
    if default is not None:
        return default
    
    # If no default and not found, raise error
    raise AttributeError(
        f"Could not find any of the following attributes: {attr_names} "
        f"in config_source of type {type(config_source)}"
    )


def get_normalized_model_config(
    model_path: str, 
    model=None
) -> Dict[str, Any]:
    """
    Extract and normalize model configuration from a HuggingFace model path.
    
    This function automatically infers the model architecture from the path,
    loads the config, and returns a standardized dim_dict with the following keys:
    - d_model: Model dimension (hidden size)
    - num_layers: Number of transformer layers
    - num_heads: Number of attention heads
    - d_head: Dimension per head (d_model // num_heads)
    - num_kv_heads: Number of key-value heads (for GQA models, defaults to num_heads)
    - d_kv: Dimension per KV head (d_model // num_kv_heads)
    - d_mlp: MLP intermediate dimension (0 if not available)
    - ln_eps: Layer normalization epsilon (defaults to 1e-5)
    
    Args:
        model_path: HuggingFace model path (e.g., "meta-llama/Llama-2-7b-hf")
        model: Optional loaded model instance (required for special cases like DeiT)
        
    Returns:
        dict: Normalized configuration dictionary (dim_dict)
    """
    # Load config from HuggingFace if not provided
    if model is None:
        config = AutoConfig.from_pretrained(model_path)
        config_source = config
    else:
        # Try to get config from model
        config_source = _get_config_from_model(model, model_path)
    
    # Extract all config values using unified extraction
    d_model = _get_attr(config_source, ATTRIBUTE_MAPPINGS["d_model"], model=model)
    num_layers = _get_attr(config_source, ATTRIBUTE_MAPPINGS["num_layers"], model=model)
    num_heads = _get_attr(config_source, ATTRIBUTE_MAPPINGS["num_heads"], model=model)
    
    # Try to get num_kv_heads, default to num_heads if not found
    num_kv_heads = _get_attr(
        config_source, 
        ATTRIBUTE_MAPPINGS["num_kv_heads"], 
        default=num_heads,
        model=model
    )
    
    # Try to get d_mlp, default to 0 if not found
    d_mlp = _get_attr(
        config_source,
        ATTRIBUTE_MAPPINGS["d_mlp"],
        default=0,
        model=model
    )
    
    # Get layer norm epsilon, default to 1e-5 if not found
    ln_eps = 1e-5  # default
    if hasattr(config_source, 'layer_norm_eps'):
        ln_eps = config_source.layer_norm_eps
    elif hasattr(config_source, 'eps'):
        ln_eps = config_source.eps
    
    # Compute derived values
    d_head = d_model // num_heads
    if "gemma" in model_path:
        d_head=config_source.query_pre_attn_scalar
    d_kv = d_model // num_kv_heads
    
    return {
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "d_head": d_head,
        "num_kv_heads": num_kv_heads,
        "d_kv": d_kv,
        "d_mlp": d_mlp,
        "ln_eps": ln_eps,
    }


# ============================================================================
# MODEL CONFIGURATIONS
# ============================================================================
# Model configurations are loaded from individual files in the model_configs/
# directory. Each model has its own config file that exports ARCHITECTURE and
# LAYER_PATHS.
#
# To add a new model:
# 1. Create a new file in model_configs/ directory (e.g., model_configs/my_model.py)
# 2. Export ARCHITECTURE and LAYER_PATHS dictionaries
# 3. The config will be automatically loaded
# ============================================================================

import os
import importlib
from pathlib import Path

# Get the directory containing model config files
_MODEL_CONFIGS_DIR = Path(__file__).parent / "model_configs"

def _load_model_configs():
    """Dynamically load all model configurations from the model_configs directory."""
    configs = {}
    
    # Iterate through all Python files in the model_configs directory
    for config_file in _MODEL_CONFIGS_DIR.glob("*.py"):
        # Skip __init__.py
        if config_file.name == "__init__.py":
            continue
        
        # Get the model name from the filename (without .py extension)
        model_name = config_file.stem
        
        try:
            # Import the module
            module_name = f"common.model_configs.{model_name}"
            module = importlib.import_module(module_name)
            
            # Get ARCHITECTURE and LAYER_PATHS from the module
            if hasattr(module, "ARCHITECTURE") and hasattr(module, "LAYER_PATHS"):
                configs[model_name] = {
                    "architecture": module.ARCHITECTURE,
                    "layer_paths": module.LAYER_PATHS,
                    "out_pos": getattr(module, "OUT_POS", -1),  # Default to -1 if not specified
                }
            else:
                raise ValueError(
                    f"Config file {config_file.name} must export both "
                    f"ARCHITECTURE and LAYER_PATHS"
                )
        except Exception as e:
            raise ImportError(
                f"Failed to load model config from {config_file.name}: {e}"
            ) from e
    
    return configs

# Load all model configurations
MODEL_CONFIGS = _load_model_configs()


# ============================================================================
# BACKWARD COMPATIBILITY DICTIONARIES
# ============================================================================
# These are kept for backward compatibility with existing code
# They are automatically generated from MODEL_CONFIGS

# ARCHITECTURE_DICT = {
#     model_name: config["architecture"]
#     for model_name, config in MODEL_CONFIGS.items()
# }

# LAYER_PATHS_DICT = {
#     model_name: config["layer_paths"]
#     for model_name, config in MODEL_CONFIGS.items()
# }


# ============================================================================
# MODEL CONFIG DATACLASS
# ============================================================================

@dataclass
class ModelConfig:
    """
    Unified model configuration dataclass that combines architecture config,
    layer paths, and normalized model dimensions.
    
    Attributes:
        model_name: Name of the model architecture (e.g., "llama", "gpt_neox")
        architecture: Architecture type ("pre_ln_parallel", "pre_ln_serial", "post_ln_serial")
        ln_type: Layer norm type ("ln" or "rms")
        mlp_type: MLP type ("mlp" or "mlp_swiglu")
        activation: Activation function ("gelu", "relu", "silu")
        layer_paths: Dictionary mapping component names to their paths in the model
        dim_dict: Normalized model dimensions dictionary
        out_pos: Output position index (-1 for last token, 0 for first token, etc.)
        model: The actual model instance (optional, stored for reference)
    """
    model_name: str
    architecture: str
    ln_type: str
    mlp_type: str
    activation: str
    layer_paths: Dict[str, str]
    dim_dict: Dict[str, Any]
    out_pos: int = -1
    model: Optional[Any] = field(default=None, repr=False)
    
    def __init__(self, *args, **kwargs):
        """Prevent direct instantiation. Use ModelConfig.from_model() instead."""
        raise TypeError(
            "ModelConfig cannot be instantiated directly. "
            "Use ModelConfig.from_model(model_name, model, model_path) instead."
        )
    
    @classmethod
    def from_model(
        cls,
        model_name: str,
        model: Any,
        model_path: Optional[str] = None
    ) -> "ModelConfig":
        """
        Create a ModelConfig instance from a model name and model instance.
        
        Args:
            model_name: Name of the model architecture (e.g., "llama", "gpt_neox")
            model: The loaded model instance
            model_path: Optional HuggingFace model path. If not provided, will try to
                       extract from model.config if available.
        
        Returns:
            ModelConfig instance with all configuration information
        
        Raises:
            ValueError: If model_name is not supported
            AttributeError: If required configuration cannot be extracted
        """
        # Get model config
        if model_name not in MODEL_CONFIGS:
            raise ValueError(
                f"Unsupported model_name '{model_name}'. "
                f"Supported models: {list(MODEL_CONFIGS.keys())}"
            )
        model_config = MODEL_CONFIGS[model_name]
        arch_config = model_config["architecture"]
        layer_paths = model_config["layer_paths"]
        out_pos = model_config.get("out_pos", -1)
        
        # Get normalized model config
        # If model_path is not provided, try to extract it from the model
        if model_path is None:
            if hasattr(model, 'config') and hasattr(model.config, 'name_or_path'):
                model_path = model.config.name_or_path
            elif hasattr(model, 'model') and hasattr(model.model, 'config') and hasattr(model.model.config, 'name_or_path'):
                model_path = model.model.config.name_or_path
            else:
                # Use a placeholder - get_normalized_model_config can work with just the model
                model_path = model_name
        
        dim_dict = get_normalized_model_config(
            model_path=model_path,
            model=model
        )
        
        # Create instance using object.__new__ to bypass __init__
        instance = object.__new__(cls)
        instance.model_name = model_name
        instance.architecture = arch_config["architecture"]
        instance.ln_type = arch_config["ln_type"]
        instance.mlp_type = arch_config["mlp_type"]
        instance.activation = arch_config["activation"]
        instance.layer_paths = layer_paths
        instance.dim_dict = dim_dict
        instance.out_pos = out_pos
        instance.model = model
        ############
        #get attention type:group query attention or vanilla attention
        num_kv_heads=dim_dict.get("num_kv_heads",None)
        instance.attention_type="gqa" if num_kv_heads is not None else "vanilla"

        ############
        return instance
    
    def get_architecture_config(self) -> Dict[str, str]:
        """Get the architecture configuration as a dictionary."""
        return {
            "architecture": self.architecture,
            "ln_type": self.ln_type,
            "mlp_type": self.mlp_type,
            "activation": self.activation,
        }
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-like access to dim_dict values."""
        return self.dim_dict[key]
    
    def get(self, key: str, default: Any = None) -> Any:
        """Allow dictionary-like get access to dim_dict values."""
        return self.dim_dict.get(key, default)
