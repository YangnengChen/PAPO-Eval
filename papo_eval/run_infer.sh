#!/usr/bin/env bash
set -euo pipefail

# which GPUs to use
export CUDA_VISIBLE_DEVICES=6
########################  Data  ########################
DATASET="hiyouga_geometry3k"
# DATASET="AI4Math_MathVerse"
# DATASET="AI4Math_MathVista"
# DATASET="We-Math_We-Math"
DATASET="MMMU_MMMU_Pro"
# DATASET="BUAADreamer_clevr_count_70k"
# DATASET="AI4Math_MathVerse_vision_dependent"
# DATASET="lscpku_LogicVista"
# DATASET="FanqingM_MMK12"

########################  Model  ########################
# # checkpoint=qwen2_5_vl_7b__dapo__papo_double_ent-0.03__ep2_rb384_gb128_mini128
# # checkpoint=qwen2_5_vl_7b__dapo__ep2_rb384_gb128_mini128
# # checkpoint=qwen2_5_vl_7b__grpo__ep2_rb384_gb128
# # checkpoint=qwen2_5_vl_7b__grpo__papo__ep2_rb384_gb128
# # checkpoint=qwen2_5_vl_3b_perc0.4_advsc0.9_pen0.06_ep2_rollout5_MINI_ROLLOUT_BATCH_SIZE384
# checkpoint=qwen2_5_vl_3b__dapo__ep2_rb384_gb128_mini128
# # checkpoint=pen0.06_ep2_rollout5_MINI_ROLLOUT_BATCH_SIZE384
# # checkpoint=VPPO-7B
# MODEL_VERSION="global_step_202"
# # MODEL_VERSION="global_step_110"
# MODEL="/data1/cyn/models/PAPO_checkpoints/${checkpoint}/${MODEL_VERSION}/actor/huggingface"
# # MODEL="/data1/cyn/models/VPPO-7B/"
# # MODEL_VERSION="last_step"


# checkpoint=pen0.06_ep2_rollout8_mini128
# checkpoint=perc0.4_advsc0.9_pen0.06_ep2_rollout8_mini128
# # checkpoint=VPPO-7B
# MODEL_VERSION="global_step_202"
# MODEL_SIZE="7b"
# # MODEL_SIZE=3b
# # MODEL_VERSION="global_step_110"
# MODEL="/data1/cyn/models/${MODEL_SIZE}_vppo/${checkpoint}/${MODEL_VERSION}/actor/huggingface"


checkpoint=qwen2_5_vl_3b__dapo_0.26__ep2_rb384_gb128_mini128_rollout8
MODEL_VERSION="global_step_202"
MODEL=/data1/cyn/models/PAPO_checkpoints/${checkpoint}

# MODEL_NAME="PAPOGalaxy-PAPO-G-Qwen2.5-VL-7B-${MODEL_VERSION}"
MODEL_NAME="${checkpoint}-${MODEL_VERSION}"

########################  Config  ########################
SAVE_PATH="infer_outputs/$MODEL_NAME/$DATASET.jsonl"
ROLLOUT_N=8

########################  Run  ########################
echo "Running inference for dataset: $DATASET → $SAVE_PATH"
echo "Using model version: $MODEL_VERSION"
# python ./papo_eval/run_infer.py \
#   --model_name_or_path "$MODEL" \
#   --model_subfolder "$MODEL_VERSION" \
#   --template qwen2_vl \
#   --cutoff_len 9216 \
#   --max_new_tokens 2048 \
#   --temperature 1.0 \
#   --top_p 1.0 \
#   --batch_size 64 \
#   --save_every 10 \
#   --save_name "$SAVE_PATH" \
#   --dataset "$DATASET" \
#   --loop_n $ROLLOUT_N

python ./papo_eval/run_infer.py \
  --model_name_or_path "$MODEL" \
  --template qwen2_vl \
  --cutoff_len 9216 \
  --max_new_tokens 2048 \
  --temperature 1.0 \
  --top_p 1.0 \
  --batch_size 64 \
  --save_every 10 \
  --save_name "$SAVE_PATH" \
  --dataset "$DATASET" \
  --loop_n $ROLLOUT_N