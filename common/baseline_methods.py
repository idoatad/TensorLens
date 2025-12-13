from common.tensorlens import TensorLens
import torch

from common import register_hooks


BASELINE_RELEVANCE_METHODS = ["attn_rollout", "attn_mean",
                            "weighted_attn_rollout","weighted_attn_mean",
                            "weighted_attn_res_LN_rollout","weighted_attn_res_LN_mean",
                            "global_enc_mean","global_enc_rollout"]

class BaselineMethods(TensorLens):
    def __init__(self, model_path:str, device:str,dtype:torch.dtype):
        super().__init__(model_path, device, dtype)
        self.num_layers=self.model_config.dim_dict["num_layers"]
        self.num_heads=self.model_config.dim_dict["num_heads"]
        self.out_pos=self.model_config.out_pos
        self.dim_dict=self.model_config.dim_dict


    def compute_relevance(self, method:str, input_ids:torch.Tensor, out_pos:int=None):
        if method not in BASELINE_RELEVANCE_METHODS:
            raise ValueError(f"Unsupported method: {method}")
        

        #forward pass to populate the hooks
        with torch.no_grad():
            outputs=self.model(input_ids,output_hidden_states=True,output_attentions=True)
        
        try:

            attn_maps=outputs.attentions
            #get rid of batch dimension:
            attn_maps=[a.squeeze(0) for a in attn_maps]
            if method == "attn_rollout":
                rel=self.attn_rollout(attn_maps)
            elif method == "attn_mean":
                rel=self.attn_mean(attn_maps)
            elif method == "weighted_attn_rollout":
                rel=self.weighted_attn_rollout(attn_maps)
            elif method == "weighted_attn_mean":
                rel=self.weighted_attn_mean(attn_maps)
            elif method == "weighted_attn_res_LN_rollout":
                rel=self.weighted_attn_res_LN_rollout(attn_maps)
            elif method == "weighted_attn_res_LN_mean":
                rel=self.weighted_attn_res_LN_mean(attn_maps)
            elif method == "global_enc_mean":
                rel=self.global_enc_mean(attn_maps)
            elif method == "global_enc_rollout":
                rel=self.global_enc_rollout(attn_maps)
        except ValueError as e:
            print(f"Error in {method}: {e}")
            return None

        #if deit then remove the cls token:
        if self.model_config.model_name=="deit" or "bert" in self.model_name:
            rel=rel[1:]

        return rel
        



    
    ############################################################
    def attn_rollout(self,attn_maps):
        """
        method #1: attention rollout - take mean of heads for each layer, rollout between layers
        """
        mean_heads_attn_maps_per_layer=[]
        for layer_idx in range(self.num_layers):
            mean_heads_attn_maps_per_layer.append(attn_maps[layer_idx].mean(dim=0)) #(heads,L,L)

        mean_heads_attn_maps_per_layer=torch.stack(mean_heads_attn_maps_per_layer) #(layers,L,L)
        relevance=self.rollout(mean_heads_attn_maps_per_layer,add_residual=True,out_pos=self.out_pos)
        return relevance.cpu().float().numpy()

    def attn_mean(self,attn_maps):
        """
        method #2: mean attention all layers and all heads
        """
        mean_heads_attn_maps_per_layer=[]
        for layer_idx in range(self.num_layers):
            mean_heads_attn_maps_per_layer.append(attn_maps[layer_idx].mean(dim=0)) #(heads,L,L)
        
        mean_attn_maps=torch.stack(mean_heads_attn_maps_per_layer).mean(dim=0) #(L,L)
        last_token_mean_attn_map=mean_attn_maps[self.out_pos]
        #row normalize:
        last_token_mean_attn_map=last_token_mean_attn_map / last_token_mean_attn_map.sum(dim=-1,keepdim=True)
        return last_token_mean_attn_map.cpu().float().numpy()

    def weighted_attn_rollout(self,attn_maps):
        """
        method #3: weighted attention rollout-weights attn matrices by the value vector norm and aggregates with rollout 
        by:
        "Attention is Not Only a Weight: Analyzing Transformers with Vector Norms"
        Goro    Kobayashi, Tatsuki Kuribayashi, Sho Yokoi, Kentaro Inui
        https://arxiv.org/abs/2004.10102
        """
        weighted_attn_maps=self.get_weighted_attn_maps(attn_maps,add_residual=False)
        relevance=self.rollout(weighted_attn_maps,add_residual=True,out_pos=self.out_pos)
        return relevance.cpu().float().numpy()


    def weighted_attn_mean(self,attn_maps):
        """
        method #4:weighted attention mean -weights attn matrices by the value vector norm and takes mean across layers
        by:
        "Attention is Not Only a Weight: Analyzing Transformers with Vector Norms"
        Goro    Kobayashi, Tatsuki Kuribayashi, Sho Yokoi, Kentaro Inui
        https://arxiv.org/abs/2004.10102
        """

        weighted_attn_maps=self.get_weighted_attn_maps(attn_maps,add_residual=False)
        relevance=weighted_attn_maps.mean(dim=0)[self.out_pos] #(L,)

        return relevance.cpu().float().numpy()
    
    def weighted_attn_res_LN_rollout(self,attn_maps):
        """
        method #5: weighted attention+residual+layernorm- rollout -adding contibutions of layernorm and residual connections to the value weighted attention
        by:
        "Incorporating Residual and Normalization Layers into Analysis of Masked Language Models"
        Goro Kobayashi, Tatsuki Kuribayashi, Sho Yokoi, Kentaro Inui
        https://arxiv.org/abs/2109.07152
        """

        attn_maps_per_layer=self.get_NresLNLN_maps(attn_maps,use_ln2=False)
        relevance=self.rollout(attn_maps_per_layer,add_residual=False,out_pos=self.out_pos)
        return relevance.cpu().float().numpy()

    def weighted_attn_res_LN_mean(self,attn_maps):
        """
        method #6: weighted attention+residual+layernorm- mean -adding contibutions of layernorm and residual connections to the value weighted attention
        by:
        "Incorporating Residual and Normalization Layers into Analysis of Masked Language Models"
        Goro Kobayashi, Tatsuki Kuribayashi, Sho Yokoi, Kentaro Inui
        https://arxiv.org/abs/2109.07152
        """

        attn_maps_per_layer=self.get_NresLNLN_maps(attn_maps,use_ln2=False)
        relevance=attn_maps_per_layer.mean(dim=0)[self.out_pos]
        return relevance.cpu().float().numpy()

    def global_enc_mean(self,attn_maps):
        """
        method #7: globalenc -mean: incorprating contributions of bith ln1 and ln2, and residual connection
        by:
        "GlobEnc: Quantifying Global Token Attribution by Incorporating the Whole Encoder Layer in Transformers"
        Ali Modarressi, Mohsen Fayyaz, Yadollah Yaghoobzadeh, Mohammad Taher Pilehvar
        https://aclanthology.org/2022.naacl-main.19/

        """
        if self.model_name  in ["gpt_neox", "phi"]:
            raise ValueError(f"gpt_neox not supported -parallel residual")
        attn_maps_per_layer=self.get_NresLNLN_maps(attn_maps,use_ln2=True)
        relevance=attn_maps_per_layer.mean(dim=0)[self.out_pos]
        return relevance.cpu().float().numpy()

    def global_enc_rollout(self,attn_maps):
        """
        method #8: globalenc -rollout: incorprating contributions of bith ln1 and ln2, and residual connection
        by:
        "GlobEnc: Quantifying Global Token Attribution by Incorporating the Whole Encoder Layer in Transformers"
        Ali Modarressi, Mohsen Fayyaz, Yadollah Yaghoobzadeh, Mohammad Taher Pilehvar
        https://aclanthology.org/2022.naacl-main.19/

        """
        if self.model_name in ["gpt_neox", "phi"]:
            raise ValueError(f"gpt_neox not supported -parallel residual")
        attn_maps_per_layer=self.get_NresLNLN_maps(attn_maps,use_ln2=True)
        relevance=self.rollout(attn_maps_per_layer,add_residual=False,out_pos=self.out_pos)
        return relevance.cpu().float().numpy()

    ###############################################################
    #Utility functions for baseline methods
    ###############################################################

    def rollout(self,attn_maps,add_residual=True,out_pos=None):
        """shared rollout function for all baseline methods"""
        L=attn_maps[0].shape[1]
        with torch.no_grad():
            I_L = torch.eye(L).to(self.device).to(self.dtype)
            prod = I_L.clone()
            for layer_idx in range(len(attn_maps)):
                A_mean = attn_maps[layer_idx] #already mean of heads

                if add_residual:
                    A_mean = A_mean + I_L

                #normalize
                A_mean = A_mean / A_mean.sum(dim=-1,keepdim=True)
                prod = A_mean@prod
                

        out_pos_rollout = prod[out_pos]
        return out_pos_rollout

    def get_weighted_attn_maps(self,attn_maps,add_residual=False):

        weighted_attn_maps=[]
        for layer_idx in range(self.num_layers):
            contribution_vectors,_=self.forward_attention_layer(layer_idx,layer_attn_maps=attn_maps[layer_idx],add_residual=add_residual)
            #norm:
            map=contribution_vectors.norm(dim=-1)
            #row normalize:
            map= map / map.sum(dim=-1,keepdim=True)
            weighted_attn_maps.append(map)
    
        return torch.stack(weighted_attn_maps) #(layers,L,L)

    def forward_attention_layer(self,layer_idx,layer_attn_maps,add_residual=False):
        
        x_attn_input=register_hooks.get_attention_input(layer_idx,self.device,self.dtype) #(L,D)
        L=x_attn_input.shape[0]

        #get Wvo_per_head:
        Wvo_per_head=self.get_Wvo_per_head(layer_idx)

        # Vectorized computation of contribution vectors
        # Pre-compute X[j,:] @ W_vo^h for all j and all heads
        # Shape: (num_heads, L, D) where each (h, j, :) is X[j,:] @ W_vo^h
        x_transformed = torch.stack([x_attn_input @ Wvo_per_head[h] for h in range(self.num_heads)], dim=0) #(num_heads,L,D)
        

        
        # Compute contributions using broadcasting and einsum
        # attn_stack: (num_heads, L, L) - A[h,i,j]
        # x_transformed: (num_heads, L, D) - X[j,:] @ W_vo^h
        # We want: sum_h A[h,i,j] * X[j,:] @ W_vo^h
        contribution_vectors = torch.einsum('hij,hjd->ijd', layer_attn_maps.to(self.device).to(self.dtype), x_transformed) #(L,L,D)
        
        # Add residual connection: 1[i=j] * X[j,:]
        if add_residual:
            # Create identity matrix and expand to match dimensions
            identity = torch.eye(L, device=self.device, dtype=self.dtype).unsqueeze(-1)  # (L, L, 1)
            residual = identity * x_attn_input # (L, L, D)
            contribution_vectors += residual
            
        return contribution_vectors,x_attn_input


    def get_Wvo_per_head(self,layer_idx):
        w_o=register_hooks.get_hooked_attn_wo_weight(layer_idx, self.device, self.dtype).T

        w_o=register_hooks.get_hooked_attn_wo_weight(layer_idx, self.device, self.dtype).T

        try:
            w_v=register_hooks.get_hooked_attn_wv_weight(layer_idx, self.device, self.dtype).T

        except ValueError: #for models where w_v is not given directly (e.g. gpt_neox/pythia)
            n_heads = self.dim_dict["num_heads"]
            d_model = self.dim_dict["d_model"]
            d_head = self.dim_dict["d_head"]

            qkv_weight = register_hooks.get_hooked_attn_qkv_weight(layer_idx, self.device, self.dtype)

            w_v=qkv_weight.reshape(n_heads, 3, d_head, d_model)[:, 2, :, :].reshape(d_model, d_model).T

        ##########################
        Wvo_per_head=[]
        if self.model_config.attention_type=="gqa":
            n_q_heads=self.dim_dict["num_heads"]
            d_head=self.dim_dict["d_head"]
            num_kv_heads=self.dim_dict["num_kv_heads"]
            num_groups=n_q_heads//num_kv_heads
            for head_idx in range(n_q_heads):
                query_head_slice_for_o_proj = slice(head_idx * d_head, (head_idx + 1) * d_head)
                w_o_h_for_query_head = w_o[query_head_slice_for_o_proj, :] 
                
                # Value projection part for the corresponding KV head
                kv_head_idx = head_idx // num_groups
                kv_head_slice_for_v_proj = slice(kv_head_idx * d_head, (kv_head_idx + 1) * d_head)
                w_v_kvh_for_query_head = w_v[:, kv_head_slice_for_v_proj]

                W_vo_head = w_v_kvh_for_query_head @ w_o_h_for_query_head
                Wvo_per_head.append(W_vo_head)
        else:
            n_heads=self.dim_dict["num_heads"]
            d_head=self.dim_dict["d_head"]
            for head in range(n_heads):
                head_slice = slice(head * d_head, (head + 1) * d_head)
                w_o_head = w_o[head_slice,:] 
                w_v_head = w_v[:,head_slice] 
                W_vo_head = w_v_head @ w_o_head
                Wvo_per_head.append(W_vo_head)




        return Wvo_per_head


    def get_NresLNLN_maps(self,attn_maps,
                        use_ln2=True):
        if self.model_name in ["bert","roberta"]:
            return self.get_NresLNLN_maps_postnorm(attn_maps,use_ln2=use_ln2)
        else:
            return self.get_NresLNLN_maps_prenorm(attn_maps,use_ln2=use_ln2)
    ########################################################################################

    def get_NresLNLN_maps_postnorm(self,attn_maps,
                                use_ln2=True):

        NresLN_maps=[]
        for layer_idx in range(self.num_layers):
            contribution_vectors,_=self.forward_attention_layer(layer_idx,attn_maps[layer_idx],add_residual=True)
            #apply layer norm:
            gamma = register_hooks.get_ln_weight(layer_idx, "ln1", self.device, self.dtype)
            L=contribution_vectors.shape[0]
            D=contribution_vectors.shape[2]
            ##########LN1
            #get std frim the original forward pass:
            hooked_varx_vec = register_hooks.get_varx_vector(
                f"layer_{layer_idx}_ln1_activation", 1e-5, self.device, self.dtype,type=self.model_config.ln_type
            ) #this is different for rms and ln
            # Vectorized centering and scaling instead of nested loops
            # Center all vectors at once by subtracting mean across last dimension
            centered = contribution_vectors - contribution_vectors.mean(dim=-1, keepdim=True)
            
            # Create scaling factors with correct broadcasting:
            # hooked_varx_vec: (L,) -> (L, 1, 1) to broadcast with (L, L, D)
            # gamma: (D,) -> (1, 1, D) to broadcast with (L, L, D)
            scaling_factors = hooked_varx_vec.unsqueeze(1).unsqueeze(2) * gamma.unsqueeze(0).unsqueeze(0)
            
            # Apply scaling to all vectors at once
            contribution_vectors = centered * scaling_factors
            ##############
            #this is the same as the vectorized computation:
            # for i in range(L):
            #     for j in range(L):
            #         contribution_vectors[i,j] = centered[i,j] * gamma * hooked_varx_vec[i]
            
            ###########3
            
            ##############LN2
            if use_ln2:
                gamma = register_hooks.get_ln_weight(layer_idx, "ln2", self.device, self.dtype)
                hooked_varx_vec = register_hooks.get_varx_vector(
                    f"layer_{layer_idx}_ln2_activation", 1e-5, self.device, self.dtype,type=self.model_config.ln_type
                ) #this is different for rms and ln
                centered = contribution_vectors - contribution_vectors.mean(dim=-1, keepdim=True)
                scaling_factors = hooked_varx_vec.unsqueeze(1).unsqueeze(2) * gamma.unsqueeze(0).unsqueeze(0)
                contribution_vectors = centered * scaling_factors
            
            ###############
                    
            map=contribution_vectors.norm(dim=-1)
            #row normalize:
            map= map / map.sum(dim=-1,keepdim=True)
            NresLN_maps.append(map)
        return torch.stack(NresLN_maps) #(layers,L,L)


    def get_NresLNLN_maps_prenorm(self,attn_maps,
                                use_ln2=True):
        """
        for prenorm the operation is: L2(AL1+I)
        since "forward_attention_layer" returns the map using the attintion input, then it is allready with LN1,
        so we just need to add the residual connection, from the input of ln1.
        """

        NresLN_maps=[]
        for layer_idx in range(self.num_layers):
            contribution_vectors,_=self.forward_attention_layer(layer_idx,attn_maps[layer_idx],add_residual=False) #(L,L,D) in prenorm we add the residual connection later

            L=contribution_vectors.shape[0]
            ##########add residual connection:
            #get ln1 input
            if self.model_name=="modernbert" and layer_idx==0: 
                contribution_vectors=contribution_vectors
            else:
                ln1_input=register_hooks.get_ln_input(f"layer_{layer_idx}_ln1_activation", self.device, self.dtype).squeeze(0) #(L,D)
                # Create identity matrix and expand to match dimensions
                identity = torch.eye(L, device=self.device, dtype=self.dtype).unsqueeze(-1)  # (L, L, 1)
                residual = identity * ln1_input.unsqueeze(0)  # (L, L, D)
                contribution_vectors += residual
                


            
            ##############LN2
            if use_ln2:
                gamma = register_hooks.get_ln_weight(layer_idx, "ln2", self.device, self.dtype)
                ln_type=self.model_config.ln_type
                hooked_varx_vec = register_hooks.get_varx_vector(
                    f"layer_{layer_idx}_ln2_activation", 1e-5, self.device, self.dtype,type=ln_type
                ) #this is different for rms and ln
                centered = contribution_vectors - contribution_vectors.mean(dim=-1, keepdim=True)
                scaling_factors = hooked_varx_vec.unsqueeze(1).unsqueeze(2) * gamma.unsqueeze(0).unsqueeze(0)
                contribution_vectors = centered * scaling_factors
            
            ###############
                    
            map=contribution_vectors.norm(dim=-1)
            #row normalize:
            map= map / map.sum(dim=-1,keepdim=True)
            NresLN_maps.append(map)
        return torch.stack(NresLN_maps) #(layers,L,L)

    
    ####################
    


