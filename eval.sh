#! /bin/bash

# Parallel mode: if MODELS is set, launch one eval per GPU in background.
# Usage example:
#   MODELS="./mA ./mB" GPUS="0 1" bash eval.sh
# Notes:
# - Each subprocess is isolated via CUDA_VISIBLE_DEVICES so device_map stays "cuda:0".
# - Datasets and generation config follow the defaults below; tweak as needed.
if [ -n "$MODELS" ]; then
  IFS=' ' read -r -a MODELS_ARR <<< "$MODELS"
  IFS=' ' read -r -a GPUS_ARR <<< "${GPUS:-}"
  for idx in "${!MODELS_ARR[@]}"; do
    MODEL_PATH="${MODELS_ARR[$idx]}"
    # Default to mapping index->GPU if GPUS not provided or shorter
    GPU_ID="${GPUS_ARR[$idx]:-$idx}"
    echo "Launching eval for model: $MODEL_PATH on GPU: $GPU_ID"
    CUDA_VISIBLE_DEVICES="$GPU_ID" evalscope eval \
      --model "$MODEL_PATH" \
      --model-args '{"device_map":"cuda:0"}' \
      --datasets aime25 mmlu_pro live_code_bench bfcl_v3 \
      --eval-batch-size 2 \
      --generation-config '{"max_tokens":8192,"top_p":0.7,"temperature":0.8}' &
  done
  wait
  exit 0
fi

evalscope eval \
 --model ./Slime_project/models/Qwen3-4B_iter_0001889 \
 --model-args '{"device_map":"cuda:0"}' \
 --datasets aime25 mmlu_pro live_code_bench bfcl_v3 \
 --eval-batch-size 2 \
 --generation-config '{"max_tokens":8192,"top_p":0.7,"temperature":0.8}' \