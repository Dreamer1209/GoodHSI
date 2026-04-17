#!/bin/bash
# ===================================================================
# run_sweep_arch.sh — 4 路并行 V1 BCE 架构消融 (8 GPU, 每路 2 GPU)
# -------------------------------------------------------------------
# 目的: 隔离 "pos_weight 策略" × "spectral_stats 副分支" 2×2 矩阵
#       找出从当前 F1=0.71 冲到 0.85+ 的最小改动集合.
#
# 4 个 config:
#   A_baseline    — fixed pos_weight(=4) + 无 spec_stats   (重现 0.71)
#   B_posdyn      — dynamic pos_weight   + 无 spec_stats
#   C_specstats   — fixed pos_weight     + 有 spec_stats
#   D_combo       — dynamic pos_weight   + 有 spec_stats   (期望最优)
#
# 所有 run 都是 V1 BCE, 因为:
#   1) F1 可直接与 POC R_wide (0.931) 对比
#   2) V2 的 F1=0 是独立 metric bug, 留到下一轮
# ===================================================================
set -e
cd "$(dirname "$0")"

PY=/hpc2hdd/home/ywen196/anaconda3/envs/spectral/bin/python
EPOCHS=${EPOCHS:-40}
BASE_OUT=experiments/ablation_arch_sweep
mkdir -p "$BASE_OUT"

# 每路用不同 master_port 避免冲突
run_cfg() {
    local name=$1
    local gpus=$2
    local port=$3
    shift 3
    local extra_args="$@"
    local out=$BASE_OUT/$name
    mkdir -p "$out"
    echo "[Launch] cfg=$name  GPUs=$gpus  port=$port  out=$out"
    CUDA_VISIBLE_DEVICES=$gpus nohup $PY -m torch.distributed.run \
        --nproc_per_node=2 \
        --master_port=$port \
        code/ablation_noise_head.py \
        --variant bce \
        --epochs $EPOCHS \
        --output-dir "$out" \
        --tag "$name" \
        $extra_args \
        > "$out/nohup.out" 2>&1 &
    echo "  PID=$!"
    sleep 3  # 错开启动避免 dataset 列文件竞争
}

run_cfg A_baseline   "0,1" 29610 --pos-weight-mode fixed
run_cfg B_posdyn     "2,3" 29620 --pos-weight-mode dynamic
run_cfg C_specstats  "4,5" 29630 --pos-weight-mode fixed  --use-spec-stats
run_cfg D_combo      "6,7" 29640 --pos-weight-mode dynamic --use-spec-stats

echo ""
echo "=========================================================="
echo " 4 路并行 sweep 已启动"
echo "=========================================================="
echo " 查看进度:       bash check_sweep_status.sh"
echo " tail 单个:      tail -f $BASE_OUT/A_baseline/nohup.out"
echo " 停止全部:       pkill -f ablation_noise_head.py"
echo "=========================================================="
