import os

import torch

from typing import List, Optional, Union
import math
from common import register_hooks
import torch.nn as nn
from common.model_config import ModelConfig
from tqdm import tqdm



class LayerNormModule(torch.nn.Module):
    def __init__(self, dim_dict, ln_role, device="cuda", dtype=torch.float32,
                 layer_idx=None, ln_type="ln"):
        super().__init__()
        self.dim_dict = dim_dict
        self.ln_role = ln_role  # "ln1", "ln2", or "final"
        self.device = device
        self.dtype = dtype
        self.ln_type = ln_type
        
        self.D = dim_dict["d_model"]
        self.L = dim_dict["L"] # Needed for repeating bias
  
        # Get ln_eps from dim_dict
        self.ln_eps_config = dim_dict.get("ln_eps", 1e-5)
        
        #setup weights:
        hook_layer_idx = layer_idx if self.ln_role != "final" else None
        
        current_ln_eps = register_hooks.get_ln_eps(hook_layer_idx, self.ln_role, default_eps=self.ln_eps_config)
        
        if self.ln_role == "final":
            varx_hook_key = "final_ln_activation"
        else:
            varx_hook_key = f"layer_{layer_idx}_{self.ln_role}_activation" # Corrected key format
            
        hooked_varx_vec = register_hooks.get_varx_vector(
            varx_hook_key, current_ln_eps, self.device, self.dtype,type=ln_type
        ) #this is different for rms and ln #shape:[L]
        self.varx_vec = hooked_varx_vec
        self.gamma_weight_vec = register_hooks.get_ln_weight(hook_layer_idx, self.ln_role, self.device, self.dtype)
        
        #setup bias:
        self.B_ln_intrinsic = register_hooks.get_ln_bias(hook_layer_idx, self.ln_role, self.device, self.dtype).repeat(self.L, 1)

    def forward(self, x):

        if self.ln_type=="ln": #for rms we dont center, and varx was already computed accordingly
            x = x - x.mean(dim=-1,keepdim=True) #shape:[B,L,1]

        x=x*(self.varx_vec.unsqueeze(0).unsqueeze(-1))
        x=x*self.gamma_weight_vec
            
        return x

    def forward_bias(self, B_in):
        if self.ln_type=="ln":
            return self.forward(B_in)+self.B_ln_intrinsic 
        elif self.ln_type=="rms": #typically no intrinsic bias for rms
            return self.forward(B_in)

class AttentionModule(torch.nn.Module):
    def __init__(self, dim_dict, device="cuda", dtype=torch.float32,layer_idx=None,model_name="gpt_neox",attention_type="vanilla"):
        super().__init__()
        self.layer_idx = layer_idx
        self.dim_dict = dim_dict
        self.device = device
        self.dtype = dtype
        self.model_name = model_name
        self.num_heads = dim_dict["num_heads"] # Store num_heads
        self.L = dim_dict["L"] # Store L
        self.attention_type = attention_type #vanilla or gqa


        self.A=register_hooks.get_attn_maps(layer_idx, self.device, self.dtype).unsqueeze(0)
        self.w_v,self.w_o,self.B_vo=self.get_Wv_Wo_B_vo()




    def get_Wv_Wo_B_vo(self) -> List[torch.Tensor]:
        w_o=register_hooks.get_hooked_attn_wo_weight(self.layer_idx, self.device, self.dtype).T
        B_o = register_hooks.get_hooked_attn_wo_bias(self.layer_idx, self.device, self.dtype) 

        w_o=register_hooks.get_hooked_attn_wo_weight(self.layer_idx, self.device, self.dtype).T
        B_o = register_hooks.get_hooked_attn_wo_bias(self.layer_idx, self.device, self.dtype)

        try:
            w_v=register_hooks.get_hooked_attn_wv_weight(self.layer_idx, self.device, self.dtype).T
            B_v = register_hooks.get_hooked_attn_wv_bias(self.layer_idx, self.device, self.dtype)

        except ValueError: #for models where w_v is not given directly (e.g. gpt_neox/pythia)
            n_heads = self.dim_dict["num_heads"]
            d_model = self.dim_dict["d_model"]
            d_head = self.dim_dict["d_head"]

            qkv_weight = register_hooks.get_hooked_attn_qkv_weight(self.layer_idx, self.device, self.dtype)
            qkv_bias = register_hooks.get_hooked_attn_qkv_bias(self.layer_idx, self.device, self.dtype)

            w_v=qkv_weight.reshape(n_heads, 3, d_head, d_model)[:, 2, :, :].reshape(d_model, d_model).T
            B_v = qkv_bias.reshape(n_heads, 3, d_head)[:, 2, :].reshape(d_model).to(self.device).to(self.dtype)

        if self.attention_type=="gqa":
            num_groups=self.dim_dict["num_heads"]//self.dim_dict["num_kv_heads"]
            B_v=B_v.repeat_interleave(num_groups,dim=0)

        B_vo=(B_v@w_o+B_o).repeat(self.L, 1).unsqueeze(0).to(self.device).to(self.dtype)

        return w_v,w_o,B_vo

    def forward(self, x):
        if self.attention_type=="gqa":
            if x.ndim==2:
                x=x.unsqueeze(0)
            B,L,D=x.shape
            n_q_heads=self.dim_dict["num_heads"]
            d_head=self.dim_dict["d_head"]

            num_kv_heads=self.dim_dict["num_kv_heads"]
            assert n_q_heads%num_kv_heads==0, "num_heads must be divisible by num_kv_heads for GQA"
            num_groups=n_q_heads//num_kv_heads

            V = (x @ self.w_v).view(B, L, num_kv_heads, d_head).transpose(1, 2) #shape:[B,num_kv_heads,L,d_head]
            V=V.repeat_interleave(num_groups, dim=1) #shape:[B,n_q_heads,L,d_head]
            heads = (self.A @ V).transpose(1, 2).contiguous().view(B, L, -1)
            Y=heads @ self.w_o
        else:
            B,L,D=x.shape
            n_heads=self.dim_dict["num_heads"]
            d_head=self.dim_dict["d_head"]
            V = (x @ self.w_v).view(B, L, n_heads, d_head).transpose(1, 2)
            heads = (self.A @ V).transpose(1, 2).contiguous().view(B, L, D)
            Y=heads @ self.w_o


        return Y

    def forward_bias(self, B_in):

        return self.forward(B_in)+self.B_vo

class MLPModule(torch.nn.Module):
    def __init__(self, dim_dict, device="cuda", dtype=torch.float32,layer_idx=None,activation="gelu"): # Modified to accept dim_dict
        super().__init__()
        self.dim_dict = dim_dict # Store dim_dict
        self.device = device
        self.dtype = dtype
        self.L = dim_dict["L"] # Store L
        self.activation = activation
        #setup weights:
        self.M1 = register_hooks.get_mlp_inproj_weight(layer_idx, self.device, self.dtype).T
        self.M2 = register_hooks.get_mlp_outproj_weight(layer_idx, self.device, self.dtype).T
        self.B_M1_intrinsic = register_hooks.get_hooked_mlp_inproj_bias(layer_idx, self.device, self.dtype).repeat(self.L, 1)
        self.B_M2_intrinsic = register_hooks.get_mlp_outproj_bias(layer_idx, self.device, self.dtype).repeat(self.L, 1)
        #activation before mlp:
        act_input = register_hooks.get_act_input(layer_idx, self.device, self.dtype)
        if self.activation == "gelu":
            self.H = 0.5 * (1.0 + torch.erf(act_input / math.sqrt(2.0)))

        elif self.activation == "relu":
            self.H = torch.relu(act_input) / act_input # relu(x)/x

        self.H=self.H.to(self.device).to(self.dtype)

        
    def forward(self, v):
        v_mlp_out = ((v @ self.M1) * self.H) @ self.M2
        return v_mlp_out

    def forward_bias(self, B_in):
        term1_b = B_in @ self.M1
        term2_b = self.B_M1_intrinsic         
        combined_pre_act_b = term1_b + term2_b
        
        B_mlp_total = (self.H * combined_pre_act_b) @ self.M2 + self.B_M2_intrinsic
        return B_mlp_total

class MLP_SWIGLU_Module(torch.nn.Module):
    def __init__(self, dim_dict, device="cuda", dtype=torch.float32,layer_idx=None,activation="silu"): # Modified to accept dim_dict
        super().__init__()
        self.dim_dict = dim_dict # Store dim_dict
        self.device = device
        self.dtype = dtype
        self.L = dim_dict["L"] # Store L
        
        #setup weights:
        self.M1 = register_hooks.get_mlp_inproj_weight(layer_idx, self.device, self.dtype).T
        self.M2 = register_hooks.get_mlp_outproj_weight(layer_idx, self.device, self.dtype).T
        self.B_M1_intrinsic = register_hooks.get_hooked_mlp_inproj_bias(layer_idx, self.device, self.dtype).repeat(self.L, 1)
        self.B_M2_intrinsic = register_hooks.get_mlp_outproj_bias(layer_idx, self.device, self.dtype).repeat(self.L, 1)
        #activation before mlp:
        act_input = register_hooks.get_act_input(layer_idx, self.device, self.dtype)
        if activation == "silu":
            self.H = torch.sigmoid(act_input)  # Corrected: use torch.sigmoid for SiLU component x * sigmoid(x)
        elif activation == "gelu":
            self.H = torch.nn.functional.gelu(act_input,approximate="tanh") / act_input  
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

        #gate output:
        self.gate_output = register_hooks.get_gate_output(layer_idx, self.device, self.dtype)
        


    def forward(self, v):


        v_after_silu = (v @ self.M1) * self.H
        v_gated = v_after_silu * self.gate_output
        v_mlp_out = v_gated @ self.M2
        

        return v_mlp_out

    def forward_bias(self, B_in):

        B_pre_silu = B_in @ self.M1+self.B_M1_intrinsic
        B_post_silu = B_pre_silu * self.H
        B_gated = B_post_silu * self.gate_output
        B_mlp_total = (B_gated @ self.M2) + self.B_M2_intrinsic
        return B_mlp_total
        

class TransformerBlockWrapper(torch.nn.Module):
    def __init__(self, model_config, layer_idx, device="cuda", dtype=torch.float32):
        super().__init__()
        self.config = model_config  # The ModelConfig dataclass
        self.dim_dict = model_config.dim_dict
        self.layer_idx = layer_idx
        self.device = device
        self.dtype = dtype
        self.architecture = model_config.architecture
        self.ln_type = model_config.ln_type
        self.mlp_type = model_config.mlp_type
        self.activation = model_config.activation
        self.model_name = model_config.model_name

        # Instantiate sub-modules for this specific layer

        self.ln1_module = LayerNormModule(self.dim_dict, "ln1", device, dtype, layer_idx, self.ln_type)
        self.attn_module = AttentionModule(self.dim_dict, device, dtype, layer_idx, self.model_name, self.config.attention_type)
        self.ln2_module = LayerNormModule(self.dim_dict, "ln2", device, dtype, layer_idx, self.ln_type)
        
        if self.mlp_type == "mlp":
            self.mlp_module = MLPModule(self.dim_dict, device, dtype, layer_idx, self.activation) 
        elif self.mlp_type == "mlp_swiglu":
            self.mlp_module = MLP_SWIGLU_Module(self.dim_dict, device, dtype, layer_idx, self.activation) 
        else:
            # Default or raise error for unsupported model_name for MLP
            print(f"Warning: MLP module for model_name '{self.model_name}' not explicitly defined, defaulting to MLPModule.")
            self.mlp_module = MLPModule(self.dim_dict, device, dtype, layer_idx)



    def forward(self, v_input): # Renamed from _forward_one_layer, layer_idx is now self.layer_idx
        # with torch.no_grad():
        torch.cuda.empty_cache()

        if self.architecture == "pre_ln_parallel":
            v_ln1 = self.ln1_module(v_input)
            v_attn_out = self.attn_module(v_ln1)
            v_ln2 = self.ln2_module(v_input)
            v_mlp_out = self.mlp_module(v_ln2)
            v_final = v_mlp_out + v_attn_out + v_input
            
        elif self.architecture == "pre_ln_serial":
            x_norm1 = self.ln1_module(v_input)
            attn_output = self.attn_module(x_norm1)
            x_after_attn = v_input + attn_output
            x_norm2 = self.ln2_module(x_after_attn)
            mlp_output = self.mlp_module(x_norm2)
            v_final = x_after_attn + mlp_output

            
        elif self.architecture == "post_ln_serial":
            attn_output = self.attn_module(v_input)
            x_after_attn_res = v_input + attn_output
            x_after_attn_ln = self.ln1_module(x_after_attn_res)
            mlp_output = self.mlp_module(x_after_attn_ln)
            x_after_mlp_res = x_after_attn_ln + mlp_output
            v_final = self.ln2_module(x_after_mlp_res)
            
        else:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        return v_final

    def forward_bias(self, B_input_to_block): # Renamed from _forward_bias_one_layer, layer_idx is self.layer_idx
        if self.architecture == "pre_ln_parallel":
            B_processed_by_ln1 = self.ln1_module.forward_bias(B_input_to_block)
            B_attn_contrib = self.attn_module.forward_bias(B_processed_by_ln1)
            B_processed_by_ln2 = self.ln2_module.forward_bias(B_input_to_block)
            B_mlp_contrib = self.mlp_module.forward_bias(B_processed_by_ln2)
            B_output_from_block = B_input_to_block + B_attn_contrib + B_mlp_contrib
            
        elif self.architecture == "pre_ln_serial":
            B_after_ln1 = self.ln1_module.forward_bias(B_input_to_block)
            B_attn_contrib = self.attn_module.forward_bias(B_after_ln1)
            B_after_attn_residual = B_input_to_block + B_attn_contrib
            
            B_after_ln2 = self.ln2_module.forward_bias(B_after_attn_residual)
            B_mlp_contrib = self.mlp_module.forward_bias(B_after_ln2)
            B_output_from_block = B_after_attn_residual + B_mlp_contrib
            
        elif self.architecture == "post_ln_serial":
            B_attn_out_before_ln = self.attn_module.forward_bias(B_input_to_block)
            B_res1_before_ln1 = B_input_to_block + B_attn_out_before_ln
            B_after_ln1 = self.ln1_module.forward_bias(B_res1_before_ln1)
            B_mlp_out_before_ln = self.mlp_module.forward_bias(B_after_ln1)
            B_res2_before_ln2 = B_after_ln1 + B_mlp_out_before_ln
            B_output_from_block = self.ln2_module.forward_bias(B_res2_before_ln2)
        else:
            raise ValueError(f"Unsupported architecture for bias calculation: {self.architecture}")
        return B_output_from_block

class ModelWrapper(torch.nn.Module):
    def __init__(
        self, 
        model, 
        device="cuda", 
        dtype=torch.float32, 
        model_config: ModelConfig = None,
        input_seq_len: int = None,
        in_layer: int = 0
    ):
        """
        Initialize ModelWrapper.
        
        Args:
            model: The PyTorch model
            device: Device to run on
            dtype: Data type
            model_config: ModelConfig instance (required)
            in_layer: Starting layer index
        """
        if model_config is None:
            raise ValueError("model_config is required")
        super().__init__()
        
        # Store the ModelConfig dataclass
        self.config = model_config
        self.dim_dict = model_config.dim_dict
        self.dim_dict["L"] = input_seq_len
        self.model_name = model_config.model_name
        self.device = device
        self.dtype = dtype
        
        self.num_layers = self.dim_dict["num_layers"]
        self.D = self.dim_dict["d_model"]

        # Instantiate a list of TransformerBlockWrappers
        self.layers = torch.nn.ModuleList(
            [
                TransformerBlockWrapper(
                    model_config, layer_idx, device, dtype
                )
                for layer_idx in range(self.num_layers)
            ]
        )
        if in_layer != 0:
            self.layers = self.layers[in_layer:]
        
        self.ln_type = model_config.ln_type
        # Final LayerNorm module remains part of the ModelWrapper
        self.final_ln_module = LayerNormModule(
            self.dim_dict, "final", device, dtype, ln_type=self.ln_type
        ) if self.model_name not in ["bert", "roberta"] else None



    def forward(self, v_initial,do_grad=False):
        v = v_initial
        if do_grad:
            for block in self.layers:
                v=block.forward(v)
 
            v_final_ln = self.final_ln_module.forward(v) if self.model_name not in ["bert", "roberta"] else v

        
        else:
            with torch.no_grad(): 
                for block in self.layers:
                    v = block.forward(v)

                v_final_ln = self.final_ln_module.forward(v) if self.model_name not in ["bert", "roberta"] else v

                
        return v_final_ln

    # _forward_bias_one_layer method is removed

    def compute_total_bias(self):
        B_accumulated = torch.zeros(self.dim_dict["L"], self.dim_dict["d_model"], device=self.device, dtype=self.dtype)
        
        with torch.no_grad():
            for block in self.layers:
                B_accumulated = block.forward_bias(B_accumulated)
            
            B_final_output = self.final_ln_module.forward_bias(B_accumulated) if self.model_name not in ["bert", "roberta"] else B_accumulated
        #squeeze if needed
        if B_final_output.ndim==3:
            B_final_output = B_final_output.squeeze(0)
        return B_final_output

