#!/usr/bin/env bash
set -euo pipefail

# --- 1. 用户配置 ---

# 设置要使用的GPU ID列表
GPU_LIST=("0" "2" "3" "4") 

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
)
# --- 结束用户配置 ---


########################  模型 (共享配置) ########################
MODEL_VERSION="global_step_202"
MODEL_SIZE="7b"

checkpoint="perc0.2_advsc0.9_pen0.06_entropy_0.2_ep2_rollout8_mini128"
MODEL_VERSION="global_step_202"
MODEL_SIZE="7b"
# MODEL_SIZE=3b
# MODEL_VERSION="global_step_110"
MODEL="/data1/cyn/models/${MODEL_SIZE}_vppo/${checkpoint}/${MODEL_VERSION}/actor/huggingface"


# MODEL="/data1/cyn/models/PAPO_checkpoints/${checkpoint}"
# MODEL_VERSION="global_step_200"

MODEL_NAME="${checkpoint}-${MODEL_VERSION}"
ROLLOUT_N=8

# 导出变量供子进程使用
export MODEL MODEL_NAME ROLLOUT_N


########################  日志配置 ########################
LOG_DIR="infer_outputs/$MODEL_NAME/logs"
mkdir -p "$LOG_DIR"
export LOG_DIR


########################  路径收集 ########################
SAVE_PATHS_FILE=$(mktemp)
trap 'rm -f "$SAVE_PATHS_FILE"' EXIT SIGINT SIGTERM
export SAVE_PATHS_FILE


########################  评估 "作业" 函数 ########################
# 这个函数保持不变，负责运行具体的 python 命令
run_single_eval() {
    local DATASET_NAME="$1"
    local GPU_ID="$2"
    local OUTPUT_FILE="$3"
    local DATASET_LOG_FILE="$4" 

    export CUDA_VISIBLE_DEVICES=$GPU_ID
    local SAVE_PATH="infer_outputs/$MODEL_NAME/$DATASET_NAME.jsonl"

    # 【输出到控制台】
    echo "[启动] $DATASET_NAME (GPU: $GPU_ID) | Log: $DATASET_LOG_FILE"

    # 【运行并重定向到日志】
    # 使用 { ... } 确保即使 python 报错，函数也能正常返回状态码，不中断主脚本
    {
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
          --loop_n $ROLLOUT_N 
    } > "$DATASET_LOG_FILE" 2>&1

    local EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "[完成] $DATASET_NAME (GPU: $GPU_ID)"
        # 写入临时文件 (原子操作需要锁，这里简单追加，并发不高通常没问题)
        echo "$SAVE_PATH" >> "$OUTPUT_FILE"
    else
        echo "[失败] $DATASET_NAME (GPU: $GPU_ID) Code: $EXIT_CODE | 详情: $DATASET_LOG_FILE" >&2
    fi
}
export -f run_single_eval


########################  动态并发控制 (Token Bucket) ########################

# 创建一个临时 FIFO (命名管道)
FIFO_PATH=$(mktemp -u)
mkfifo "$FIFO_PATH"

# 将文件描述符 9 绑定到这个 FIFO，用于读写
# 9<> 意味着以读写模式打开 FD 9
exec 9<> "$FIFO_PATH"
rm "$FIFO_PATH" # 删除文件系统中的入口，FD 9 依然保持打开状态

# --- 初始化令牌池 ---
# 将所有可用的 GPU ID 写入管道，作为初始令牌
for gpu in "${GPU_LIST[@]}"; do
    echo "$gpu" >&9
done


echo "开始并行评估 (动态抢占模式)..."
echo "模型: $MODEL_NAME"
echo "任务总数: ${#DATASET_LIST[@]}"
echo "可用 GPU: ${GPU_LIST[*]}"
echo "--------------------------------------------------------"

# --- 遍历任务列表 ---
for DATASET_NAME in "${DATASET_LIST[@]}"; do
    
    # 1. 获取令牌 (GPU)
    # read -u 9 会尝试从 FD 9 读取一行。
    # 如果管道为空（所有GPU都在忙），脚本会在这里 **阻塞等待**，直到有 GPU 被放回。
    read -u 9 GPU_ID
    
    # 2. 启动后台任务
    # ( ... ) & 在后台子 Shell 中运行
    (
        # 定义日志路径
        LOG_FILE="$LOG_DIR/${DATASET_NAME}.log"
        
        # 运行评估
        run_single_eval "$DATASET_NAME" "$GPU_ID" "$SAVE_PATHS_FILE" "$LOG_FILE"
        
        # 3. 归还令牌
        # 无论任务成功还是失败，必须将 GPU ID 写回管道，
        # 否则该 GPU 将永久丢失，导致脚本死锁。
        echo "$GPU_ID" >&9
        
    ) & # <--- 放入后台运行

done

# --- 等待完成 ---
# 此时主循环已经把所有任务都“分发”出去了（或者正在阻塞等待分发），
# 我们需要等待所有后台子进程（&）执行完毕。
wait

# 关闭文件描述符
exec 9>&-

echo "========================================================"
echo "所有评估已完成。"
echo "详细日志: $LOG_DIR"
echo "Saved Paths:"
echo "========================================================"
sort -u "$SAVE_PATHS_FILE"