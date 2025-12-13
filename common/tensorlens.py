from transformers import AutoTokenizer
import torch

from common import register_hooks
import torch
import torch

from tqdm import tqdm
from common.model_wrapper import ModelWrapper
from common.model_config import ModelConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
from transformers import AutoFeatureExtractor, ViTForImageClassification


def min_max_normalize(v):
    return (v - v.min()) / (v.max() - v.min())
BASELINE_RELEVANCE_METHODS=[]#TODO
TENSOR_RELEVANCE_METHODS=["tensor_norm","tensor_input+norm","tensor_input+output","tensor_input+class"]

class TensorLens:
    def __init__(self, model_path:str, device:str,dtype:torch.dtype):
        self.model_name=self.modelpath2name(model_path)
        if self.model_name in ["bert", "roberta","modernbert"]:
            model=AutoModelForSequenceClassification.from_pretrained(model_path,torch_dtype="auto",trust_remote_code=True).to(device)
            self.tokenizer=AutoTokenizer.from_pretrained(model_path,use_fast=True,trust_remote_code=True)

        elif "deit" in model_path:
            try:
                self.feature_extractor=AutoFeatureExtractor.from_pretrained(model_path)
                model=ViTForImageClassification.from_pretrained(model_path).to(device)
            except:
                print(f"Error loading deit model from {model_path}")
                exit()

        else:
            model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype="auto",trust_remote_code=True).to(device)
            self.tokenizer=AutoTokenizer.from_pretrained(model_path,use_fast=True,trust_remote_code=True)

        #TODO: add berts and deits
        model.eval()
        model.to(dtype) #TODO: we dont move to not hurt forward pass, computation of tensor is later done in specified dtype
        model.config._attn_implementation = "eager"
        self.model=model
        self.device=device
        self.dtype=dtype
        self.model_path=model_path
        self.model_config=ModelConfig.from_model(model_name=self.model_name,model=model,model_path=model_path)
        # register hooks:
        register_hooks.register_forward_hooks(model, model_config=self.model_config)

    def modelpath2name(self, model_path:str):
        model_path=model_path.lower()
        if "opt" in model_path:
            return "opt"
        elif "gpt_neox" in model_path or "pythia" in model_path:
            return "gpt_neox"
        elif "llama" in model_path:
            return "llama"
        elif "gemma" in model_path:
            return "gemma"
        elif "modern" in model_path:
            return "modernbert"

        elif "roberta" in model_path:
            return "roberta"
        elif "bert" in model_path:
            return "bert"
        if "deit" in model_path:
            return "deit"
        if "phi" in model_path:
            return "phi"
        if "qwen" in model_path:
            return "qwen"
        else:
            raise ValueError(f"Unsupported model: {model_path}")

    def compute_full_tensor_in_forward_mode(self,input_ids:torch.Tensor,batch_size:int,full_device:str):
        """
        computes the full L,D,L,D tensor for the model with respect to all output positions,
        using L*D forward passes on the model wrapper, one per input position (possibly batched),
        returns the full tensor (L,D,L,D) and the total bias (L,D)
        """
        #forward pass to populate the hooks:
        with torch.no_grad():
            outputs=self.model(input_ids,output_attentions=True,output_hidden_states=True)

        if self.model_config.model_name=="deit":
            L = 14*14+1
        else:
            L = input_ids.shape[0] if not input_ids.ndim==2 else input_ids.shape[1]
        D = self.model_config.dim_dict["d_model"]

        model_wrapper = ModelWrapper(self.model, self.device, self.dtype, model_config=self.model_config,input_seq_len=L)


        
        M_final=torch.zeros(L,D,L,D,device=full_device,dtype=self.dtype)
        global_size = L * D
        for start_idx in tqdm(range(0, global_size, batch_size), desc="Batched full matrix"):
            current_batch_size = min(batch_size, global_size - start_idx)
            v_init_batch = torch.zeros(current_batch_size, L, D, device=self.device, dtype=self.dtype)
            global_indices = list(range(start_idx, start_idx + current_batch_size))
            for i, global_idx in enumerate(global_indices):
                l = global_idx % L    
                d = global_idx // L   
                v_init_batch[i, l, d] = 1.0

            v_final_batch = model_wrapper.forward(v_init_batch)
            
            for i, global_idx in enumerate(global_indices):
                l = global_idx % L
                d = global_idx // L
                M_final[:,:,l,d] = v_final_batch[i].to(full_device)

        ##########
        #get bias:
        B=model_wrapper.compute_total_bias()
        
        return M_final,B


    def compute_tensor_for_single_out_pos_with_jacobian(self,input_ids,out_pos=None):
        """computes the tensor for a single output position with respect to the input embeddings,
        uses the jacobian of the model_wrapper
        """
        #first forward to fill the hooks
        with torch.no_grad():
            if self.model_config.model_name=="modernbert": #TODO:fix
                attention_mask=torch.ones_like(input_ids)
                outputs=self.model(input_ids,attention_mask=attention_mask,output_attentions=True,output_hidden_states=True)
            else:
                outputs=self.model(input_ids,output_attentions=True,output_hidden_states=True)
        


        full_input_embeds=register_hooks.get_first_layer_input(self.device, self.dtype)
        #get L from input_embeds:
        L=full_input_embeds.shape[0] if full_input_embeds.ndim==2 else full_input_embeds.shape[1]

        model_wrapper=ModelWrapper(model=self.model,device=self.device,dtype=self.dtype,model_config=self.model_config,
                                    input_seq_len=L)

        if out_pos is None:
            #we override the default out_pos from the model_config
            out_pos = self.model_config.out_pos


        
        def forward_full_embeds(full_embeds):
            outputs=model_wrapper(full_embeds.unsqueeze(0),do_grad=True).squeeze(0)
            if False and model_name=="modernbert": #TODO:fix
                #return mean of hidden states across all tokens
                return outputs.mean(dim=0)
            else:
                return outputs[out_pos,:]



        # print(f"full_input_embeds.shape: {full_input_embeds.shape}")
        jacobian = torch.autograd.functional.jacobian(
            forward_full_embeds, full_input_embeds.squeeze(0).to(self.device).to(self.dtype), vectorize=True
        )


        return jacobian,full_input_embeds.squeeze(0),outputs #(D,L,D), (L,D), output


    def compute_relevance(self,method:str,input_ids:torch.Tensor,out_pos:int=None,class_id:int=None,
                         jacobian:torch.Tensor=None,input_embeds:torch.Tensor=None,outputs:torch.Tensor=None):

        if method not in TENSOR_RELEVANCE_METHODS:
            raise ValueError(f"Unsupported method: {method}")
        
        # Set out_pos from model_config if not provided (needed for indexing operations below)
        if out_pos is None:
            out_pos = self.model_config.out_pos
        
        if jacobian is None:
            jacobian,input_embeds,outputs=self.compute_tensor_for_single_out_pos_with_jacobian(input_ids,out_pos=out_pos)
            
        #jacobian: (D,L,D), input_embeds: (L,D)
        try:
            with torch.no_grad():
                if method == "tensor_norm":
                    rel = jacobian.norm(dim=(0, -1))  # L2 norm across first and last dimensions (D,L,D)-> (L,)
                    #normalize:
                    rel = rel /jacobian.norm()

                elif method == "tensor_input+norm":
                    JX = torch.einsum('ijk,jk->ij', jacobian, input_embeds) #(D,L)
                    rel = JX.norm(dim=0)
                    #normalize:
                    rel = rel /JX.norm()

                elif method == "tensor_input+output":
                    # Get the output embeddings (after final LN for models that have it)
                    out_hidden = outputs.hidden_states[-1].squeeze(0)
                    # For ViT/DeiT, hidden_states[-1] is BEFORE final LN, but we need AFTER
                    if self.model_name == "deit":
                        out_hidden = self.model.vit.layernorm(out_hidden.unsqueeze(0)).squeeze(0)
                    out_embeds = out_hidden[out_pos] #D last token vector
                    # rel= torch.einsum('i,ijk,jk->j', out_embeds.to(self.dtype).T, jacobian.to(self.dtype), input_embeds.to(self.dtype))  #(L,)
                    rel= torch.einsum('i,ijk,jk->j', out_embeds.to(self.dtype), jacobian.to(self.dtype), input_embeds.to(self.dtype))  #(L,)
                    #normalize:
                    rel = rel /out_embeds.norm()

                elif method == "tensor_input+class":
                    if self.model_name in ["bert", "roberta"]:
                        raise ValueError(f"tensor_input+class is not supported for {self.model_name}")
                    U=register_hooks.get_lm_head_weight(self.device, self.dtype).T #(D,num_classes)
                    rel = torch.einsum('i,ijk,jk->j', U[:, class_id].to(self.dtype), jacobian, input_embeds.to(self.dtype))

                    signed=True 
                    if not signed:
                        rel = torch.abs(rel)
                    #normalize:
                    rel = rel /U[:, class_id].norm()
        except ValueError as e:
            print(f"Error in {method}: {e}")
            return None
        
        #if deit then remove the cls token:
        if self.model_config.model_name=="deit" or "bert" in self.model_name:
            rel=rel[1:]

        return rel.cpu().float().numpy()

    def test_tensor_forwardpass_correctness(self,input_ids:torch.Tensor,out_pos:int=None,full_device:str=None,batch_size:int=1000):
        if full_device is None:
            full_device=self.device
        
        # Set out_pos from model_config if not provided (must be done before using it)
        if out_pos is None:
            out_pos = self.model_config.out_pos

        jacobian,input_embeds,outputs=self.compute_tensor_for_single_out_pos_with_jacobian(input_ids,out_pos=out_pos)
        T,B=self.compute_full_tensor_in_forward_mode(input_ids,batch_size=batch_size,full_device=full_device)
        T=T.to(self.device).to(self.dtype)
        B=B.to(self.device).to(self.dtype)
        with torch.no_grad():

            #test dfference between jacobian and T computation methods:
            diff_jacobian_T=T[out_pos,:,:,:].cpu().float()-jacobian.cpu().float()
            print(f"max abs diff jacobian and T: {torch.max(torch.abs(diff_jacobian_T))}")

            #test difference between tensor forward pass and last hidden state:
            last_hidden_state=outputs.hidden_states[-1].squeeze(0)
            # For ViT/DeiT, hidden_states[-1] is BEFORE final LN, but model_wrapper includes final LN
            # So we need to apply final LN to get the correct comparison target
            if self.model_name == "deit":
                # Apply final layernorm to get the actual output that model_wrapper produces
                last_hidden_state = self.model.vit.layernorm(last_hidden_state.unsqueeze(0)).squeeze(0)
            tensor_last_hidden_state=torch.einsum('ldij,ij->ld', T, input_embeds.squeeze(0))+B
            diff_last_hidden_state=last_hidden_state-tensor_last_hidden_state
            print(f"max abs diff last hidden state and tensor last hidden state: {torch.max(torch.abs(diff_last_hidden_state))}")

            #if possible, test logit difference between tensor forward pass and logits:
            if "bert" not in self.model_name:
                #we dont test this for bert cause it has multiple layers and non-linearities in the classifier
                U=register_hooks.get_lm_head_weight(self.device, self.dtype).T #(D,K)
                U_bias=register_hooks.get_lm_head_bias(self.device, self.dtype)

                logits_tensor=torch.einsum('ldij,ij,dk->lk', T, input_embeds.squeeze(0), U)  #(L,K)
                logits_tensor_bias=B@U+U_bias
                logits_tensor=logits_tensor+logits_tensor_bias

                # For DeiT/ViT classification, logits are computed from a single position (CLS token)
                # outputs.logits has shape (1, K), not (1, L, K)
                # We compare the logits for the output position with actual logits
                if self.model_name == "deit":
                    # For DeiT, outputs.logits is computed from position 0 (CLS token)
                    diff_logits = outputs.logits.squeeze(0) - logits_tensor[out_pos]
                else:
                    # For LLMs, outputs.logits has shape (1, L, K)
                    diff_logits = outputs.logits.squeeze(0)[out_pos] - logits_tensor[out_pos]
                print(f"max abs diff logits and tensor logits: {torch.max(torch.abs(diff_logits))}")






