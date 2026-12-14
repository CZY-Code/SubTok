import os


def sketching(model):
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type == "qwen2_5_vl":
        from .qwen2_5_vl import apply_qwen2_5_vl_sketching
        return apply_qwen2_5_vl_sketching(model)

    # Keep the existing LLaVA path lazy so importing the wrapper for a native
    # Qwen2.5-VL model does not require or modify LLaVA classes.
    from .llava_archV2 import LlavaMetaForCausalLM_sketching
    from .modeling_qwen2V2 import Qwen2Model_sketching

    print("################################")
    print("########### Sketching ##########")
    print("################################")

    from llava.model.llava_arch import LlavaMetaForCausalLM
    LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = LlavaMetaForCausalLM_sketching.prepare_inputs_labels_for_multimodal
    LlavaMetaForCausalLM.encode_images = LlavaMetaForCausalLM_sketching.encode_images
    LlavaMetaForCausalLM.encode_images_multi = LlavaMetaForCausalLM_sketching.encode_images_multi
    
    # LlavaMetaForCausalLM.cluster_dpc_knn = LlavaMetaForCausalLM_sketching.cluster_dpc_knn
    # LlavaMetaForCausalLM.merge_tokens_by_clustering = LlavaMetaForCausalLM_sketching.merge_tokens_by_clustering
    LlavaMetaForCausalLM.add_newline_token = LlavaMetaForCausalLM_sketching.add_newline_token

    LlavaMetaForCausalLM.divided_feat = LlavaMetaForCausalLM_sketching.divided_feat
    LlavaMetaForCausalLM.spatiotemporal_compression = LlavaMetaForCausalLM_sketching.spatiotemporal_compression
    LlavaMetaForCausalLM.merge_tokens_by_sketch = LlavaMetaForCausalLM_sketching.merge_tokens_by_sketch

    
    if os.getenv("INNER_k") is not None and os.getenv("INNER_r") is not None:
        print("INNER")
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
        Qwen2Model.forward = Qwen2Model_sketching.forward
    else:
        print("INNER (w/o M)")
    
    return model
