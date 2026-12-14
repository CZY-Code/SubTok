# [earlytom, sketching]
# attn_implementation=flash_attention_2

export WRAPPER=sketching
export RETAIN_RATIO=0.20
export T=0.5
export M=6
# export INNER_k=22
# export INNER_r=0.5
export PRUNE_LAYERS="12,14"
export SKETCH_TOPK=2 #2
export MODELSIZE=0.5b

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch --num_processes=8 --main_process_port=25000 \
-m lmms_eval \
--model llava_onevision \
--model_args pretrained=lmms-lab/llava-onevision-qwen2-${MODELSIZE}-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=32,attn_implementation=flash_attention_2 \
--tasks longvideobench_val_v \
--batch_size 1 \
--output_path ./logs/ov-${MODELSIZE}-${WRAPPER}/longvideobench_val_v/${RETAIN_RATIO}
