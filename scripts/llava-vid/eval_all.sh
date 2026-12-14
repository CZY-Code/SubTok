# [earlytom, sketching]
# attn_implementation=flash_attention_2

export WRAPPER=sketching
export RETAIN_RATIO=0.10
export T=0.5
export M=6
# export INNER_k=24
# export INNER_r=0.5
export PRUNE_LAYERS="12,14"
export SKETCH_TOPK=1 #2
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch --num_processes=8 --main_process_port=25000 \
-m lmms_eval \
--model llava_vid \
--model_args pretrained=lmms-lab/LLaVA-Video-7B-Qwen2,conv_template=qwen_1_5,mm_spatial_pool_mode=average,max_frames_num=64,attn_implementation=flash_attention_2 \
--tasks mvbench,egoschema,videomme,longvideobench_val_v \
--batch_size 1 \
--output_path ./logs/vid-7b-${WRAPPER}/${RETAIN_RATIO}

