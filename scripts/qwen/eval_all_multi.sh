# Native Qwen2.5-VL prefill token compression.

set -e  # Exit immediately if any command fails

export WRAPPER=sketching
export SKETCH_TOPK=4
export VERSION=V6
export EVENT_LEVEL=True
export EMA=0.9
export T=0.3
export M=8
export FRAME_COMPRESS_PASSES=1
export SKETCH_LOG_STATS=1
# INNER compression and in-ViT PRUNE_LAYERS are intentionally not used.
unset INNER_k
unset INNER_r
unset PRUNE_LAYERS

for RETAIN_RATIO in 0.10 0.15 0.20 0.25; do
    export RETAIN_RATIO
    echo "=========================================="
    echo "Running with RETAIN_RATIO=${RETAIN_RATIO}"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    accelerate launch --num_processes=8 --main_process_port=25000 \
    -m lmms_eval \
    --model qwen2_5_vl \
    --force_simple \
    --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct,min_pixels=37632,max_pixels=200704,max_num_frames=768,attn_implementation=flash_attention_2 \
    --tasks videomme \
    --batch_size 1 \
    --output_path ./logs/qwen2_5_vl-${WRAPPER}/all/${RETAIN_RATIO}
done

# curl -X POST -H "Content-Type: application/json" -d @<path_to_json_file> https://validation-server.onrender.com/api/upload/
