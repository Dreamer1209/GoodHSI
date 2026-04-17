#!/bin/bash
# ==============================================================================
# NRG Training Launch Script (2x A800 DDP)
# ==============================================================================

set -e

# 配置
EXP_NAME="nrg_v1"
NGPUS=2
CONFIG="code/configs/default.yaml"

# 清理旧进程
pkill -f "train_v2.py" 2>/dev/null || true
sleep 1

echo "=============================================="
echo "NRG Training: ${EXP_NAME}"
echo "GPUs: ${NGPUS}x A800-80GB"
echo "Config: ${CONFIG}"
echo "=============================================="

cd /hpc2hdd/home/ywen196/code1/GoodHSI

# DDP 多卡训练
CUDA_VISIBLE_DEVICES=0,1 \
/hpc2hdd/home/ywen196/anaconda3/envs/spectral/bin/torchrun \
    --nproc_per_node=${NGPUS} \
    --master_port=29500 \
    code/train_v2.py \
    --config ${CONFIG} \
    --exp_name ${EXP_NAME} \
    2>&1 | tee experiments/${EXP_NAME}_train.log
