#!/bin/bash
# ===================================================================
# run_sweep_alpha.sh — V2 IAW-L1 的 α sweep (8 GPU, 每路 2 GPU)
# -------------------------------------------------------------------
# 目的: 验证 Intensity-Aware Weighted L1 能否把 V2 的 F1 从 0 拉起来,
#       并找到最优的正样本放大倍数 α.
#
# 4 个 config (均为 V2 regression, 13 维参数回归):
#   alpha1   — α=1.0  (baseline, 等价朴素 L1, 作为下界对照)
#   alpha2   — α=2.0  (轻度放大)
#   alpha4   — α=4.0  (论文默认, 与 BCE pos_weight=4 对齐)
#   alpha8   — α=8.0  (强放大, 看是否过拟合正样本)
#
# 数据: --max-samples 200  (小规模快速迭代)
# Epochs: 30 (30*200 samples ≈ 足够收敛看趋势)
# ===================================================================
set -e
cd "$(dirname "$0")"

PY=/hpc2hdd/home/ywen196/anaconda3/envs/spectral/bin/python
EPOCHS=${EPOCHS:-30}
MAX_SAMPLES=${MAX_SAMPLES:-200}
BASE_OUT=experiments/ablation_v2_alpha_sweep
mkdir -p "$BASE_OUT"

run_cfg() {
    local name=$1
    local gpus=$2
    local port=$3
    local alpha=$4
    local out=$BASE_OUT/$name
    mkdir -p "$out"
    echo "[Launch] cfg=$name  GPUs=$gpus  port=$port  α=$alpha  out=$out"
    CUDA_VISIBLE_DEVICES=$gpus nohup $PY -m torch.distributed.run \
        --nproc_per_node=2 \
        --master_port=$port \
        code/ablation_noise_head.py \
        --variant regression \
        --epochs $EPOCHS \
        --max-samples $MAX_SAMPLES \
        --reg-alpha $alpha \
        --output-dir "$out" \
        --tag "$name" \
        > "$out/nohup.out" 2>&1 &
    echo "  PID=$!"
    sleep 3
}

run_cfg alpha1   "0,1" 29710 1.0
run_cfg alpha2   "2,3" 29720 2.0
run_cfg alpha4   "4,5" 29730 4.0
run_cfg alpha8   "6,7" 29740 8.0

echo ""
echo "=========================================================="
echo " 4 路 V2 α sweep 已启动 (max_samples=$MAX_SAMPLES, ep=$EPOCHS)"
echo "=========================================================="
echo " 查看进度:       bash check_alpha_sweep.sh"
echo " tail 单个:      tail -f $BASE_OUT/alpha4/nohup.out"
echo " 停止全部:       pkill -9 -f ablation_noise_head.py"
echo "=========================================================="
