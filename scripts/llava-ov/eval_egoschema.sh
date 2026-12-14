# [earlytom, sketching]
# attn_implementation=flash_attention_2

export WRAPPER=sketching
export RETAIN_RATIO=0.10
export T=0.5 #0.5
export M=6
# export INNER_k=18
# export INNER_r=0.5
# export PRUNE_LAYERS="12,14"
export PRUNE_LAYERS="20,22"
export SKETCH_TOPK=1
export MODELSIZE=0.5b

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch --num_processes=8 --main_process_port=25000 \
-m lmms_eval \
--model llava_onevision \
--model_args pretrained=lmms-lab/llava-onevision-qwen2-${MODELSIZE}-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=32,attn_implementation=flash_attention_2 \
--tasks egoschema \
--batch_size 1 \
--output_path ./logs/ov-${MODELSIZE}-${WRAPPER}/egoschema/${RETAIN_RATIO}

# curl -X POST -H "Content-Type: application/json" -d @<path_to_json_file> https://validation-server.onrender.com/api/upload/
# curl -X POST -H "Content-Type: application/json" -d @inference_results_egoschema_MC_2026-07-15-11-48-36.json https://validation-server.onrender.com/api/upload/