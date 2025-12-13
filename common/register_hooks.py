import torch
from typing import Optional, Union
from common.model_config import ModelConfig

HOOKED_VALUES = {}
_registered_hooks_handles = []

def _get_nested_attr(obj, path: str):
    """
    Get a nested attribute from an object using a dot-separated path.
    Example: _get_nested_attr(layer_module, "attention.output.LayerNorm")
    """
    attrs = path.split('.')
    for attr in attrs:
        obj = getattr(obj, attr)
    return obj


def _clear_hooks_data():
    global HOOKED_VALUES
    HOOKED_VALUES.clear()

def _get_input_hook(name):
    def hook(module, input_args, output):
        # input_args is a tuple, actual input is input_args[0]
        if input_args and isinstance(input_args[0], torch.Tensor):
            HOOKED_VALUES[name] = input_args[0].detach().clone()
        # else:
        #     print(f"Warning: Input for {name} is not a single tensor: {type(input_args[0])}")
    return hook

def _get_output_hook(name):
    def hook(module, input_args, output):
        if isinstance(output, torch.Tensor):
            HOOKED_VALUES[name] = output.detach().clone()
        elif isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            # Common for outputs like (hidden_states, present_key_value)
            HOOKED_VALUES[name] = output[0].detach().clone()
        # else:
        #     print(f"Warning: Output for {name} is not a tensor or expected tuple structure: {type(output)}")
    return hook

def _get_attention_probs_hook(name):
    def hook(module, input_args, output):
        # GPTNeoXAttention stores attention_probs if config.output_attentions is True
        # and returns (attn_output, present_key_value, attn_weights)
        # attn_weights is the attention_probs
        ##########
        found_attn_weights = False
        for i in range(len(output)):
            #attn_weights is is shape (B, H, L, L)
            if isinstance(output[i], torch.Tensor):
                if output[i].shape[0] == 1 and len(output[i].shape) == 4 and output[i].shape[-1] == output[i].shape[-2]:
                    HOOKED_VALUES[name] = output[i].detach().clone()
                    found_attn_weights = True
    
            

        ########
        if not found_attn_weights:
            ##########for deit:
            if hasattr(module, 'attn'):
                attn_weights = module.attn
                if attn_weights is not None:
                    HOOKED_VALUES[name] = attn_weights.detach().clone()
                    found_attn_weights = True
            ##########
            if not found_attn_weights:
                raise ValueError(f"Attention weights not found for {name}")

        # else:
        #     print(f"Warning: attention_probs not found or in unexpected format for {name}")
    return hook

def clear_hooks():
    global _registered_hooks_handles, HOOKED_VALUES
    _clear_hooks_data()
    clear_registered_hooks()


def register_forward_hooks(
    model: torch.nn.Module, 
    model_config: ModelConfig,
):
    """
    Register forward hooks on the model for extracting intermediate activations.
    
    Args:
        model: The PyTorch model to register hooks on
        model_config: ModelConfig instance, or model_name string, or None to auto-create
        model_name: Model name (used if model_config is None or a string)
        seq_len: Sequence length (required if creating ModelConfig)
    """
    global _registered_hooks_handles, HOOKED_VALUES
    _clear_hooks_data()
    clear_registered_hooks()


    paths = model_config.layer_paths



    try:
        
        decoder = _get_nested_attr(model, paths["decoder"]) if "decoder" in paths.keys() else model
        layers_collection = _get_nested_attr(decoder, paths["layers_collection"])
        #if paths has final_ln:
        if "final_ln" in paths.keys():
            final_ln_module = _get_nested_attr(decoder, paths["final_ln"])
        else:
            final_ln_module = None
    except AttributeError as e:
        raise AttributeError(f"Could not find standard module paths. Please verify `model_layer_paths`. Error: {e}")


    # Hook the input to the first layer (this captures input_embeds + position_embeds)
    if len(layers_collection) > 0:
        first_layer_module = layers_collection[0]
        # Hook the input to the first layer to capture combined embeddings
        handle = first_layer_module.register_forward_hook(
            _get_input_hook("first_layer_input")
        )
        _registered_hooks_handles.append(handle)

    for i, layer_module in enumerate(layers_collection):
        try:
            # MODIFIED: Use new path keys
            ln1_module = _get_nested_attr(layer_module, paths["ln1"]) if "ln1" in paths.keys() else layer_module #in opt, lns are in the block class
            attn_module = _get_nested_attr(layer_module, paths["attn"]) if "attn" in paths.keys() else layer_module #in opt, attn is in the block class
            try:
                attn_wo_module = _get_nested_attr(attn_module, paths["attn_wo"]) # Changed path key
            except:
                attn_wo_module = _get_nested_attr(layer_module, paths["attn_wo"]) # Changed path key

            ln2_module = _get_nested_attr(layer_module, paths["ln2"]) if "ln2" in paths.keys() else layer_module #in opt, lns and mlps are in the block class
            
            if "post_attention_layernorm" in paths.keys():
                post_attention_layernorm_module = _get_nested_attr(layer_module, paths["post_attention_layernorm"])
            if "post_feedforward_layernorm" in paths.keys():
                post_feedforward_layernorm_module = _get_nested_attr(layer_module, paths["post_feedforward_layernorm"])
            
            mlp_module = _get_nested_attr(layer_module, paths["mlp"]) if "mlp" in paths.keys() else layer_module #in opt, mlp is in the block class
            mlp_inproj_module = _get_nested_attr(mlp_module, paths["mlp_inproj"]) # Changed path key
            mlp_outproj_module = _get_nested_attr(mlp_module, paths["mlp_outproj"]) # Changed path key
            #####gate_proj
            # if "gate_proj" in paths.keys():
            #     gate_proj_module = _get_nested_attr(mlp_module, paths["gate_proj"])
   
            
            #########

            if "attn_qkv" in paths.keys():
                attn_qkv_module = None
                attn_qkv_module = _get_nested_attr(attn_module, paths["attn_qkv"])
            elif "attn_wv" in paths.keys():
                attn_qkv_module = None
                attn_wv_module = _get_nested_attr(attn_module, paths["attn_wv"])
            else:
                raise ValueError(f"Invalid attn_qkv path: {paths['attn_qkv']}")
            mlp_gate_proj_module = None
            if "mlp_gate_proj" in paths.keys():
                mlp_gate_proj_module = _get_nested_attr(mlp_module, paths["mlp_gate_proj"]) # This will be mlp_module.w_1
        except AttributeError as e:
            raise AttributeError(f"Could not find standard module paths within layer {i}. Please verify `model_layer_paths`. Error: {e}")

        # 1. For varx_1 (input to input_layernorm)
        handle = ln1_module.register_forward_hook(
            _get_input_hook(f"layer_{i}_ln1_activation") # Clarified key for activation
        )
        _registered_hooks_handles.append(handle)
        # MODIFIED: Use new HOOKED_VALUES keys for ln1
        if model_config.model_name == "modernbert" and i==0:
            print(f"in modernbert layer {i}")
        else:
            HOOKED_VALUES[f"layer_{i}_ln1_weight"] = ln1_module.weight.detach().clone()
            if hasattr(ln1_module, 'bias') and ln1_module.bias is not None:
                HOOKED_VALUES[f"layer_{i}_ln1_bias"] = ln1_module.bias.detach().clone()
            else:
                HOOKED_VALUES[f"layer_{i}_ln1_bias"] = torch.zeros(ln1_module.weight.shape[0], device=ln1_module.weight.device, dtype=ln1_module.weight.dtype).detach()
            if hasattr(ln1_module, 'eps'):
                HOOKED_VALUES[f"layer_{i}_ln1_eps"] = ln1_module.eps


        # 2. For attn_maps (attention_probs from attention module)
        handle = attn_module.register_forward_hook(
            _get_attention_probs_hook(f"layer_{i}_attn_maps")
        )
        _registered_hooks_handles.append(handle)
        
        # NEW: Hook for attention layer input
        # handle = attn_module.register_forward_hook(
        #     _get_input_hook(f"layer_{i}_attn_input")
        # )
        ###########
        handle=ln1_module.register_forward_hook(
            _get_output_hook(f"layer_{i}_attn_input")
        )
        _registered_hooks_handles.append(handle)
        
        
        #########3
        _registered_hooks_handles.append(handle)
        
        if attn_qkv_module is not None:
            HOOKED_VALUES[f"layer_{i}_attn_qkv_weight"] = attn_qkv_module.weight.detach().clone()
            if hasattr(attn_qkv_module, 'bias') and attn_qkv_module.bias is not None:
                HOOKED_VALUES[f"layer_{i}_attn_qkv_bias"] = attn_qkv_module.bias.detach().clone()
            else:
                HOOKED_VALUES[f"layer_{i}_attn_qkv_bias"] = torch.zeros(attn_qkv_module.weight.shape[0], device=attn_qkv_module.weight.device, dtype=attn_qkv_module.weight.dtype).detach()
        elif attn_wv_module is not None:
            HOOKED_VALUES[f"layer_{i}_attn_wv_weight"] = attn_wv_module.weight.detach().clone()
            if hasattr(attn_wv_module, 'bias') and attn_wv_module.bias is not None:
                HOOKED_VALUES[f"layer_{i}_attn_wv_bias"] = attn_wv_module.bias.detach().clone()
            else:
                HOOKED_VALUES[f"layer_{i}_attn_wv_bias"] = torch.zeros(attn_wv_module.weight.shape[0], device=attn_wv_module.weight.device, dtype=attn_wv_module.weight.dtype).detach()
        # MODIFIED: Use new HOOKED_VALUES keys for attn_wo
        HOOKED_VALUES[f"layer_{i}_attn_wo_weight"] = attn_wo_module.weight.detach().clone()
        if hasattr(attn_wo_module, 'bias') and attn_wo_module.bias is not None:
            HOOKED_VALUES[f"layer_{i}_attn_wo_bias"] = attn_wo_module.bias.detach().clone()
        else:
            HOOKED_VALUES[f"layer_{i}_attn_wo_bias"] = torch.zeros(attn_wo_module.weight.shape[0], device=attn_wo_module.weight.device, dtype=attn_wo_module.weight.dtype).detach()
        

        # 3. For varx_2 (input to post_attention_layernorm)
        handle = ln2_module.register_forward_hook(
            _get_input_hook(f"layer_{i}_ln2_activation") # Clarified key for activation
        )
        _registered_hooks_handles.append(handle)
        HOOKED_VALUES[f"layer_{i}_ln2_weight"] = ln2_module.weight.detach().clone()
        if hasattr(ln2_module, 'bias') and ln2_module.bias is not None:
            HOOKED_VALUES[f"layer_{i}_ln2_bias"] = ln2_module.bias.detach().clone()
        else:
            HOOKED_VALUES[f"layer_{i}_ln2_bias"] = torch.zeros(ln2_module.weight.shape[0], device=ln2_module.weight.device, dtype=ln2_module.weight.dtype).detach()
        if hasattr(ln2_module, 'eps'):
            HOOKED_VALUES[f"layer_{i}_ln2_eps"] = ln2_module.eps
        ######################################
        if model_config.model_name == "gemma":
            handle=post_attention_layernorm_module.register_forward_hook(
                _get_input_hook(f"layer_{i}_post_attention_layernorm_activation")
            )
            _registered_hooks_handles.append(handle)
            HOOKED_VALUES[f"layer_{i}_post_attention_layernorm_weight"] = post_attention_layernorm_module.weight.detach().clone()
            if hasattr(post_attention_layernorm_module, 'bias') and post_attention_layernorm_module.bias is not None:
                HOOKED_VALUES[f"layer_{i}_post_attention_layernorm_bias"] = post_attention_layernorm_module.bias.detach().clone()
            else:
                HOOKED_VALUES[f"layer_{i}_post_attention_layernorm_bias"] = torch.zeros(post_attention_layernorm_module.weight.shape[0], device=post_attention_layernorm_module.weight.device, dtype=post_attention_layernorm_module.weight.dtype).detach()
            if hasattr(post_attention_layernorm_module, 'eps'):
                HOOKED_VALUES[f"layer_{i}_post_attention_layernorm_eps"] = post_attention_layernorm_module.eps
            ######################################
            handle=post_feedforward_layernorm_module.register_forward_hook(
                _get_input_hook(f"layer_{i}_post_feedforward_layernorm_activation")
            )
            _registered_hooks_handles.append(handle)
            HOOKED_VALUES[f"layer_{i}_post_feedforward_layernorm_weight"] = post_feedforward_layernorm_module.weight.detach().clone()
            if hasattr(post_feedforward_layernorm_module, 'bias') and post_feedforward_layernorm_module.bias is not None:
                HOOKED_VALUES[f"layer_{i}_post_feedforward_layernorm_bias"] = post_feedforward_layernorm_module.bias.detach().clone()
            else:
                HOOKED_VALUES[f"layer_{i}_post_feedforward_layernorm_bias"] = torch.zeros(post_feedforward_layernorm_module.weight.shape[0], device=post_feedforward_layernorm_module.weight.device, dtype=post_feedforward_layernorm_module.weight.dtype).detach()
            if hasattr(post_feedforward_layernorm_module, 'eps'):
                HOOKED_VALUES[f"layer_{i}_post_feedforward_layernorm_eps"] = post_feedforward_layernorm_module.eps
            ######################################
        
        
        
        ####################################

        # 4. For act_input (output of mlp_inproj)
        handle = mlp_inproj_module.register_forward_hook(
            _get_output_hook(f"layer_{i}_mlp_act_input") 
        )
        _registered_hooks_handles.append(handle)
        # MODIFIED: Use new HOOKED_VALUES keys for mlp_inproj and mlp_outproj
        HOOKED_VALUES[f"layer_{i}_mlp_inproj_weight"] = mlp_inproj_module.weight.detach().clone()
        if hasattr(mlp_inproj_module, 'bias') and mlp_inproj_module.bias is not None:
            HOOKED_VALUES[f"layer_{i}_mlp_inproj_bias"] = mlp_inproj_module.bias.detach().clone()
        else:
            HOOKED_VALUES[f"layer_{i}_mlp_inproj_bias"] = torch.zeros( mlp_inproj_module.weight.shape[0], device=mlp_inproj_module.weight.device, dtype=mlp_inproj_module.weight.dtype).detach()

        HOOKED_VALUES[f"layer_{i}_mlp_outproj_weight"] = mlp_outproj_module.weight.detach().clone()
        if hasattr(mlp_outproj_module, 'bias') and mlp_outproj_module.bias is not None:
            HOOKED_VALUES[f"layer_{i}_mlp_outproj_bias"] = mlp_outproj_module.bias.detach().clone()
        else:
            HOOKED_VALUES[f"layer_{i}_mlp_outproj_bias"] = torch.zeros(mlp_outproj_module.weight.shape[0], device=mlp_outproj_module.weight.device, dtype=mlp_outproj_module.weight.dtype).detach()

        # Hook for SwiGLU gate output (output of w_1 for Pico)
        if mlp_gate_proj_module is not None: # This will be true for Pico
            handle = mlp_gate_proj_module.register_forward_hook(
                _get_output_hook(f"layer_{i}_mlp_gate_output")
            )
            _registered_hooks_handles.append(handle)
        if model_config.model_name=="modernbert":
            handle=mlp_inproj_module.register_forward_hook(
                _get_input_hook(f"layer_{i}_mlp_input")
            )
            _registered_hooks_handles.append(handle)
        #########
        # HOOKED_VALUES[f"layer_{i}_mlp_gate_proj_weight"] = mlp_gate_proj_module.weight.detach().clone()
        # if hasattr(mlp_gate_proj_module, 'bias') and mlp_gate_proj_module.bias is not None:
        #     HOOKED_VALUES[f"layer_{i}_mlp_gate_proj_bias"] = mlp_gate_proj_module.bias.detach().clone()
        # else:
        #     HOOKED_VALUES[f"layer_{i}_mlp_gate_proj_bias"] = torch.zeros(mlp_gate_proj_module.weight.shape[0], device=mlp_gate_proj_module.weight.device, dtype=mlp_gate_proj_module.weight.dtype).detach()
        
        ######



    # 5. For last_varx and last_hidden_states (input to final_layernorm)
    if final_ln_module is not None:
        handle = final_ln_module.register_forward_hook(
            _get_input_hook("final_ln_activation") # Clarified key for activation
        )
        _registered_hooks_handles.append(handle)
        HOOKED_VALUES["final_ln_weight"] = final_ln_module.weight.detach().clone()
        if hasattr(final_ln_module, 'bias') and final_ln_module.bias is not None:
            HOOKED_VALUES["final_ln_bias"] = final_ln_module.bias.detach().clone()
        else:
            HOOKED_VALUES["final_ln_bias"] = torch.zeros(final_ln_module.weight.shape[0], device=final_ln_module.weight.device, dtype=final_ln_module.weight.dtype).detach()
        if hasattr(final_ln_module, 'eps'):
            HOOKED_VALUES["final_ln_eps"] = final_ln_module.eps
    
    # 6. For lm_head (language modeling head) - store weight and bias only
    if "lm_head" in paths.keys():
        try:
            lm_head_module = _get_nested_attr(model, paths["lm_head"])
            # Store lm_head weight and bias
            HOOKED_VALUES["lm_head_weight"] = lm_head_module.weight.detach().clone()
            if hasattr(lm_head_module, 'bias') and lm_head_module.bias is not None:
                HOOKED_VALUES["lm_head_bias"] = lm_head_module.bias.detach().clone()
            else:
                # Create zero bias if it doesn't exist
                HOOKED_VALUES["lm_head_bias"] = torch.zeros(
                    lm_head_module.weight.shape[0], 
                    device=lm_head_module.weight.device, 
                    dtype=lm_head_module.weight.dtype
                ).detach()
        except AttributeError:
            # Some models might not have lm_head (e.g., encoder-only models)
            pass
    
    # print(f"Registered {len(_registered_hooks_handles)} hooks and stored parameters.")

def clear_registered_hooks():
    global _registered_hooks_handles
    for handle in _registered_hooks_handles:
        handle.remove()
    _registered_hooks_handles = []
    # print("Cleared all registered hooks.")

# --- Getter functions to be used by tensor_att_gpt_neox.py ---

# MODIFIED: Added ln_eps parameter, removed layernorm_module
def get_varx_vector(hook_key: str, ln_eps: float, device, dtype,type="ln"):
    """
    Computes the 1/sqrt(variance + eps) vector from hooked LayerNorm input.
    Assumes hooked input is (batch_size_hook_pass, seq_len, hidden_size).
    The variance is computed over the last dimension (features).
    """
    input_tensor = HOOKED_VALUES.get(hook_key).to(device).to(dtype) # (B=1, L, D)
    if input_tensor is None:
        raise ValueError(f"Hooked value {hook_key} not found in HOOKED_VALUES.")
    if type=="ln":
        var_val = input_tensor.var(dim=-1, unbiased=False) # shape (B=1, L)
    elif type=="rms":
        var_val = input_tensor.pow(2).mean(dim=-1) # shape (B=1, L)
    else:
        raise ValueError(f"Invalid type: {type}")

    hooked_varx_vec = torch.rsqrt(var_val + ln_eps) # var_val is (B=1, L)
    return hooked_varx_vec.squeeze(0)
def get_ln_input(hook_key: str, device, dtype):
    input_tensor = HOOKED_VALUES.get(hook_key).to(device).to(dtype) # (B=1, L, D)
    if input_tensor is None:
        raise ValueError(f"Hooked value {hook_key} not found in HOOKED_VALUES.")
    return input_tensor


def get_hooked_parameter(key: str, device, dtype):
    param = HOOKED_VALUES.get(key)
    if param is None:
        raise ValueError(f"Hooked parameter {key} not found.")
    return param.to(device).to(dtype)

def get_ln_weight(layer_idx: Optional[int], ln_role: str, device, dtype):
    # ln_role can be "input", "post_attn", or "final"
    if ln_role == "final":
        key = f"final_ln_weight"
    # MODIFIED: Key construction for "input" role
    elif ln_role == "ln1":
        key = f"layer_{layer_idx}_ln1_weight"
    elif ln_role == "ln2": # e.g. "post_attn"
        key = f"layer_{layer_idx}_ln2_weight" # Assumes ln_role matches the stored key part
    elif ln_role == "post_attention_layernorm":
        key = f"layer_{layer_idx}_post_attention_layernorm_weight"
    elif ln_role == "post_feedforward_layernorm":
        key = f"layer_{layer_idx}_post_feedforward_layernorm_weight"
    else:
        raise ValueError(f"Invalid ln_role: {ln_role}")
    return get_hooked_parameter(key, device, dtype)

def get_ln_bias(layer_idx: Optional[int], ln_role: str, device, dtype):
    if ln_role == "final":
        key = f"final_ln_bias"
    # MODIFIED: Key construction for "input" role
    elif ln_role == "ln1":
        key = f"layer_{layer_idx}_ln1_bias"
    elif ln_role == "ln2": # e.g. "post_attn"
        key = f"layer_{layer_idx}_ln2_bias" # Assumes ln_role matches the stored key part
    elif ln_role == "post_attention_layernorm":
        key = f"layer_{layer_idx}_post_attention_layernorm_bias"
    elif ln_role == "post_feedforward_layernorm":
        key = f"layer_{layer_idx}_post_feedforward_layernorm_bias"
    return get_hooked_parameter(key, device, dtype)

def get_ln_eps(layer_idx: Optional[int], ln_role: str, default_eps: float):
    if ln_role == "final":
        key = f"final_ln_eps"
    # MODIFIED: Key construction for "input" role
    elif ln_role == "ln1":
        key = f"layer_{layer_idx}_ln1_eps"
    elif ln_role == "ln2": # e.g. "post_attn"
        key = f"layer_{layer_idx}_ln2_eps" # Assumes ln_role matches the stored key part
    elif ln_role == "post_attention_layernorm":
        key = f"layer_{layer_idx}_post_attention_layernorm_eps"
    elif ln_role == "post_feedforward_layernorm":
        key = f"layer_{layer_idx}_post_feedforward_layernorm_eps"
    return HOOKED_VALUES.get(key, default_eps)


def get_attn_maps(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_maps"
    raw_attn_maps = HOOKED_VALUES.get(key)
    if raw_attn_maps is None:
        raise ValueError(f"Hooked attn_maps for layer {layer_idx} not found in HOOKED_VALUES.")
    # raw_attn_maps from hook is (batch_hook_pass, num_heads, seq_len, seq_len)
    # We need (num_heads, seq_len, seq_len)
    # Assuming batch_size for hook pass is 1, or we take the first element.
    return raw_attn_maps.squeeze(0).to(device).to(dtype)

def get_act_input(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_act_input"
    raw_act_input = HOOKED_VALUES.get(key)
    if raw_act_input is None:
        raise ValueError(f"Hooked mlp_act_input for layer {layer_idx} not found in HOOKED_VALUES.")
    # raw_act_input from hook is (batch_hook_pass, L, d_mlp)
    # We need (L, d_mlp)
    return raw_act_input.squeeze(0).to(device).to(dtype)
def modernbert_get_mlp_input(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_input"
    raw_act_input = HOOKED_VALUES.get(key)
    if raw_act_input is None:
        raise ValueError(f"Hooked mlp_act_input for layer {layer_idx} not found in HOOKED_VALUES.")
    # raw_act_input from hook is (batch_hook_pass, L, d_mlp)
    return raw_act_input.squeeze(0).to(device).to(dtype)
def get_gate_output(layer_idx: int, device, dtype):
    """Retrieves the hooked output of the MLP's gate projection layer (e.g., w_1(x) in SwiGLU)."""
    key = f"layer_{layer_idx}_mlp_gate_output"
    raw_gate_output = HOOKED_VALUES.get(key)
    if raw_gate_output is None:
        raise ValueError(f"Hooked mlp_gate_output for layer {layer_idx} not found in HOOKED_VALUES.")
    # raw_gate_output from hook is (batch_hook_pass, L, d_mlp_intermediate)
    # We need (L, d_mlp_intermediate)
    return raw_gate_output.squeeze(0).to(device).to(dtype)

def get_hooked_last_hidden_states(device, dtype):
    key = "final_ln_activation" # This is the input to final_layer_norm
    raw_LH = HOOKED_VALUES.get(key)
    if raw_LH is None:
        raise ValueError(f"Hooked {key} (for last_hidden_states) not found in HOOKED_VALUES.")
    # raw_LH from hook is (batch_hook_pass, L, D)
    # We need (L, D)
    return raw_LH.squeeze(0).to(device).to(dtype)

# MODIFIED: Renamed getter and updated key
def get_hooked_attn_wo_weight(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_wo_weight"
    return get_hooked_parameter(key, device, dtype)

# MODIFIED: Renamed getter and updated key
def get_hooked_attn_wo_bias(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_wo_bias"
    return get_hooked_parameter(key, device, dtype)

def get_hooked_attn_wv_weight(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_wv_weight"
    return get_hooked_parameter(key, device, dtype)

def get_hooked_attn_wv_bias(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_wv_bias"
    return get_hooked_parameter(key, device, dtype)

def get_hooked_attn_qkv_weight(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_qkv_weight"
    param = HOOKED_VALUES.get(key)
    if param is None:
        raise ValueError(f"Hooked qkv_weight for layer {layer_idx} not found.")
    return param.to(device).to(dtype)

def get_hooked_attn_qkv_bias(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_attn_qkv_bias"
    param = HOOKED_VALUES.get(key)
    if param is None:
        raise ValueError(f"Hooked qkv_bias for layer {layer_idx} not found.")
    return param.to(device).to(dtype)

# MODIFIED: Renamed getters and updated keys
def get_mlp_inproj_weight(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_inproj_weight"
    return get_hooked_parameter(key, device, dtype)

def get_hooked_mlp_inproj_bias(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_inproj_bias"
    return get_hooked_parameter(key, device, dtype)

def get_mlp_outproj_weight(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_outproj_weight"
    return get_hooked_parameter(key, device, dtype)

def get_mlp_outproj_bias(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_outproj_bias"
    return get_hooked_parameter(key, device, dtype)

def get_mlp_gate_proj_weight(layer_idx: int, device, dtype):
    key = f"layer_{layer_idx}_mlp_gate_proj_weight"
    return get_hooked_parameter(key, device, dtype)

def get_attention_input(layer_idx: int, device, dtype):
    """Get the direct input to the attention layer"""
    key = f"layer_{layer_idx}_attn_input"
    raw_attn_input = HOOKED_VALUES.get(key)
    if raw_attn_input is None:
        raise ValueError(f"Hooked attention input for layer {layer_idx} not found in HOOKED_VALUES.")
    # raw_attn_input from hook is (batch_hook_pass, L, D)
    # We need (L, D)
    return raw_attn_input.squeeze(0).to(device).to(dtype)

def get_lm_head_weight(device, dtype):
    """Get the weight matrix of the language modeling head."""
    key = "lm_head_weight"
    param = HOOKED_VALUES.get(key)
    if param is None:
        raise ValueError(f"Hooked lm_head_weight not found in HOOKED_VALUES.")
    return param.to(device).to(dtype)

def get_lm_head_bias(device, dtype):
    """Get the bias vector of the language modeling head."""
    key = "lm_head_bias"
    param = HOOKED_VALUES.get(key)
    if param is None:
        raise ValueError(f"Hooked lm_head_bias not found in HOOKED_VALUES.")
    return param.to(device).to(dtype)

def get_first_layer_input(device, dtype):
    """Get the input to the first layer (includes input embeddings + position embeddings if applicable)."""
    key = "first_layer_input"
    raw_input = HOOKED_VALUES.get(key)
    if raw_input is None:
        raise ValueError(f"Hooked first_layer_input not found in HOOKED_VALUES.")
    # raw_input from hook is (batch_hook_pass, L, D)
    # We need (L, D)
    return raw_input.squeeze(0).to(device).to(dtype)


###############################################
from typing import List

