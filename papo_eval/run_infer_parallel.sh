#!/usr/bin/env bash
set -euo pipefail

# --- 1. 用户配置 ---

# 设置要使用的GPU ID列表
# GPU_LIST=("4") 
GPU_LIST=("0" "2" "3") 
# 设置所有要运行的数据集
DATASET_LIST=(
    "MathVision_test"
    "hiyouga_geometry3k"
    "AI4Math_MathVerse"
    "AI4Math_MathVista"
    "We-Math_We-Math"
    "MMMU_MMMU_Pro"
    "BUAADreamer_clevr_count_70k"
    "AI4Math_MathVerse_vision_dependent"
    "lscpku_LogicVista"                                       
    "FanqingM_MMK12"
)
# --- 结束用户配置 ---


########################  模型 (共享配置) ########################
# checkpoint=qwen2_5_vl_3b__dapo_0.26__ep2_rb384_gb128_mini128_rollout8
# checkpoint=qwen2_5_vl_3b_perc0.4_advsc0.9_pen0.06_ep2_rollout5_MINI_ROLLOUT_BATCH_SIZE384
# MODEL_VERSION="global_step_202"
# MODEL=/data1/cyn/models/PAPO_checkpoints/${checkpoint}

# checkpoint=pen0.06_ep2_rollout8_mini128
# checkpoint=perc0.4_advsc0.9_pen0.06_entropy_0.2_ep2_rollout8_mini128
# checkpoint=qwen2_5_vl_7b__dapo__papo_double_ent-0.03__ep2_rb384_gb128_mini128
# checkpoint=perc0.4_advsc0.9_pen0.06_ep2_rollout8_mini128
# checkpoint=clip_ratio_high0.26_ep2_rollout8_mini128
# checkpoint=length_limit_loss_avg_mode_token_clip_ratio_high0.28_ep2_rollout8_mini128
# checkpoint=length_limit_300_loss_avg_mode_token_clip_ratio_high0.28_ep2_rollout8_mini128
# checkpoint=length_limit_600_loss_avg_mode_token_clip_ratio_high0.28_ep2_rollout8_mini128_use_entopy_advantage_shaping_true_alpha_0.4_kappa_2.0
# checkpoint=qwen2_5_vl_7b__dapo_clip_high_0.28_EBA_false_SFT_0.08_step_200
# checkpoint=qwen2_5_vl_7b__dapo_clip_high_0.28_EBA_false_SFT_0.08_perc0.4_entropy_0.4_step_202
checkpoint=qwen2_5_vl_7b__dapo_clip_high_0.28_EBA_false_SFT_0.10_perc0.2_entropy_0.4_step_250
# checkpoint=VPPO-7B
MODEL_VERSION="global_step_250"
MODEL_SIZE="7b"
# MODEL_SIZE=3b
# MODEL_VERSION="global_step_110"
# MODEL="/data1/cyn/models/${MODEL_SIZE}_vppo/${checkpoint}/${MODEL_VERSION}/actor/huggingface"
MODEL="/data1/cyn/models/${MODEL_SIZE}_vppo/${checkpoint}"




# checkpoint="qwen2_5_vl_7b__dapo_clip_high_0.28_EBA_false_SFT_0.06"
# MODEL="/data1/cyn/models/PAPO_checkpoints/${checkpoint}"
# MODEL_VERSION="global_step_200"



MODEL_NAME="${checkpoint}-${MODEL_VERSION}"
ROLLOUT_N=8

# 将共享变量导出，以便子shell(后台作业)可以访问它们
export MODEL MODEL_NAME ROLLOUT_N


########################  日志配置 ########################
LOG_DIR="infer_outputs/$MODEL_NAME/logs"
mkdir -p "$LOG_DIR"
export LOG_DIR # 导出，供 worker 函数使用


########################  路径收集 ########################
# 创建一个临时文件来收集所有保存路径
SAVE_PATHS_FILE=$(mktemp)
trap 'rm -f "$SAVE_PATHS_FILE"' EXIT SIGINT SIGTERM
export SAVE_PATHS_FILE # 导出，供 worker 函数使用


########################  评估 "作业" 函数 ########################
# (此函数定义单个评估作业，保持不变)
run_single_eval() {
    local DATASET_NAME="$1"
    local GPU_ID="$2"
    local OUTPUT_FILE="$3"
    local DATASET_LOG_FILE="$4" 

    export CUDA_VISIBLE_DEVICES=$GPU_ID
    local SAVE_PATH="infer_outputs/$MODEL_NAME/$DATASET_NAME.jsonl"

    # 【输出到控制台】
    echo "[启动] $DATASET_NAME (GPU: $GPU_ID) | Log: $DATASET_LOG_FILE"

    # 【重定向到日志】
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
      --dataset "$DATASET_NAME" \
      --loop_n $ROLLOUT_N \
      > "$DATASET_LOG_FILE" 2>&1 \
      || { 
           echo "[失败] $DATASET_NAME (GPU: $GPU_ID) | 详情见: $DATASET_LOG_FILE" >&2
           return 1 
         }

    # 【输出到控制台】
    echo "[完成] $DATASET_NAME (GPU: $GPU_ID)"
    
    # 【写入临时文件】
    echo "$SAVE_PATH" >> "$OUTPUT_FILE"
}
export -f run_single_eval


########################  "Worker" (工人) 函数 (新) ########################
#
# 此函数是一个“工人”，它被绑定到一个特定的 GPU。
# 它会按顺序处理分配给它的所有数据集。
#
# 参数 1: GPU_ID (此工人绑定的GPU)
# 参数 2...: 分配给此工人的所有 DATASET 名称
#
run_worker() {
    local GPU_ID="$1"
    shift # 移除第1个参数(GPU_ID)，$@ 中现在只剩下数据集名称
    
    # 【输出到控制台】
    echo "[Worker $GPU_ID] 启动. 共分配了 $# 个任务."

    # 遍历分配给自己的所有数据集
    for DATASET_NAME in "$@"; do
        local DATASET_LOG_FILE="$LOG_DIR/${DATASET_NAME}.log"
        
        # 运行单个评估作业
        run_single_eval "$DATASET_NAME" "$GPU_ID" "$SAVE_PATHS_FILE" "$DATASET_LOG_FILE"
    done
    
    # 【输出到控制台】
    echo "[Worker $GPU_ID] 所有任务完成. 退出."
}
export -f run_worker


########################  并行运行器逻辑 (核心修改) ########################

N_GPUS=${#GPU_LIST[@]}
N_DATASETS=${#DATASET_LIST[@]}

echo "开始并行评估 (Worker Pool 模式)..."
echo "模型: $MODEL_NAME"
echo "任务总数: $N_DATASETS"
echo "Worker (GPU) 数量: $N_GPUS (${GPU_LIST[*]})"
echo "日志目录: $LOG_DIR"
echo "--------------------------------------------------------"

# 1. 为每个 Worker (GPU) 创建一个任务列表
# 我们需要创建 N_GPUS 个数组 (例如 worker_tasks_0, worker_tasks_1, ...)
# Bash 4.3+ 支持 nameref (declare -n)，但为了更好的兼容性，
# 我们使用 'eval' 来动态地向数组追加元素。
# (注意: 'eval' 通常有风险，但在这里我们完全控制输入，是安全的)

# 1.a. 初始化 N_GPUS 个空数组
for (( i=0; i<$N_GPUS; i++ )); do
    eval "worker_tasks_$i=()"
done

# 1.b. 像发牌一样，将数据集分配到各个数组中
for (( i=0; i<$N_DATASETS; i++ )); do
    DATASET=${DATASET_LIST[i]}
    WORKER_INDEX=$((i % N_GPUS))
    
    # 将数据集追加到对应的 worker 任务列表
    # (注意 $DATASET 周围的引号)
    eval "worker_tasks_$WORKER_INDEX+=(\"$DATASET\")"
done

# 2. 启动 N_GPUS 个 Worker (每个都在后台运行)
for (( i=0; i<$N_GPUS; i++ )); do
    # 获取此 Worker 对应的 GPU ID
    GPU_ID=${GPU_LIST[i]}
    
    # 动态获取此 Worker 的任务列表 (例如 'worker_tasks_0')
    # 我们需要 'eval' 来展开这个数组
    tasks_array_name="worker_tasks_$i"
    
    # 检查此 Worker 是否被分配了任务
    # (如果任务数 < GPU数，某些 worker 可能没任务)
    task_count_eval="echo \${#$tasks_array_name[@]}"
    task_count=$(eval $task_count_eval)

    if [[ $task_count -gt 0 ]]; then
        # 【输出到控制台】
        echo "[管理器] 启动 Worker (GPU $GPU_ID) 来处理 $task_count 个任务..."
        
        # 启动 Worker
        # 'eval' 用于将数组 ${worker_tasks_i[@]} 展开为参数列表
        # 最终命令类似: run_worker "0" "dataset_A" "dataset_B" &
        eval "run_worker \"$GPU_ID\" \"\${$tasks_array_name[@]}\" &"
        
    else
        # 【输出到控制台】
        echo "[管理器] Worker (GPU $GPU_ID) 没有分配到任务，跳过."
    fi
done

# 3. 等待所有后台 Worker 完成
echo "--------------------------------------------------------"
echo "所有 Workers 已启动，等待所有任务完成..."
wait

echo "========================================================"
echo "所有评估已完成。"
echo "详细日志已按数据集保存在: $LOG_DIR"
echo "所有输出的 Save Paths:"
echo "========================================================"
# 排序并去重后输出所有路径
sort -u "$SAVE_PATHS_FILE"