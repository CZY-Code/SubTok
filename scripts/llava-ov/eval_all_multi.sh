# [earlytom, sketching]
# attn_implementation=flash_attention_2

set -e  # Exit immediately if any command fails

export WRAPPER=sketching
export T=0.5 #[0.3, 0.5, 0.7]
export M=6
# export INNER_k=18
# export INNER_r=0.5
# export PRUNE_LAYERS="12,14"
export PRUNE_LAYERS="6,14,20"
export SKETCH_TOPK=4
export MODELSIZE=7b
export VERSION=V6

for RETAIN_RATIO in 0.10 0.15 0.20 0.25; do
    export RETAIN_RATIO
    echo "=========================================="
    echo "Running with RETAIN_RATIO=${RETAIN_RATIO}"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    accelerate launch --num_processes=8 --main_process_port=25000 \
    -m lmms_eval \
    --model llava_onevision \
    --model_args pretrained=lmms-lab/llava-onevision-qwen2-${MODELSIZE}-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=32,attn_implementation=flash_attention_2 \
    --tasks mvbench,egoschema,videomme,longvideobench_val_v \
    --batch_size 1 \
    --output_path ./logs/ov-${MODELSIZE}-${WRAPPER}/all/${RETAIN_RATIO}
done

# curl -X POST -H "Content-Type: application/json" -d @<path_to_json_file> https://validation-server.onrender.com/api/upload/
