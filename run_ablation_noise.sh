#!/bin/bash
# ==============================================================================
# run_ablation_noise.sh — 并行跑 V1 (BCE) + V2 (Regression) ablation
# ==============================================================================
# V1: GPU 0-3   → experiments/ablation_noise_head/bce/
# V2: GPU 4-7   → experiments/ablation_noise_head/regression/
# ==============================================================================

set -e

PY=/hpc2hdd/home/ywen196/anaconda3/envs/spectral/bin/python
ROOT=/hpc2hdd/home/ywen196/code1/GoodHSI
OUT=${ROOT}/experiments/ablation_noise_head
SCRIPT=${ROOT}/code/ablation_noise_head.py

EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-12}
PATCH_SIZE=${PATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-6}

mkdir -p "${OUT}/bce" "${OUT}/regression"

cd "${ROOT}"

echo "=================================================================="
echo " Launching V1 (BCE) on GPUs 0-3  →  ${OUT}/bce/nohup.out"
echo " Launching V2 (L1)  on GPUs 4-7  →  ${OUT}/regression/nohup.out"
echo " epochs=${EPOCHS} batch_size=${BATCH_SIZE} patch_size=${PATCH_SIZE}"
echo "=================================================================="

# ---------- V1: BCE (GPU 0-3) ----------
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 \
  ${PY} -m torch.distributed.run \
    --nproc_per_node=4 --master_port=29510 \
    ${SCRIPT} \
      --variant bce \
      --epochs ${EPOCHS} \
      --batch-size ${BATCH_SIZE} \
      --patch-size ${PATCH_SIZE} \
      --num-workers ${NUM_WORKERS} \
      --output-dir "${OUT}/bce" \
      > "${OUT}/bce/nohup.out" 2>&1 &

PID_V1=$!
echo "[V1-BCE] PID=${PID_V1}"

# ---------- V2: Regression (GPU 4-7) ----------
sleep 5  # 错开 DDP 初始化
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=4 \
  ${PY} -m torch.distributed.run \
    --nproc_per_node=4 --master_port=29520 \
    ${SCRIPT} \
      --variant regression \
      --epochs ${EPOCHS} \
      --batch-size ${BATCH_SIZE} \
      --patch-size ${PATCH_SIZE} \
      --num-workers ${NUM_WORKERS} \
      --output-dir "${OUT}/regression" \
      > "${OUT}/regression/nohup.out" 2>&1 &

PID_V2=$!
echo "[V2-Reg] PID=${PID_V2}"

echo ""
echo "=================================================================="
echo " Monitor with:"
echo "   tail -f ${OUT}/bce/nohup.out"
echo "   tail -f ${OUT}/regression/nohup.out"
echo " Compare CSVs with:"
echo "   paste <(cut -d, -f1,4,6 ${OUT}/bce/metrics.csv) \\"
echo "         <(cut -d, -f4,6,11 ${OUT}/regression/metrics.csv)"
echo "=================================================================="
echo ""
echo "PIDs: V1=${PID_V1}  V2=${PID_V2}"

# 可选: wait 两者结束
# wait ${PID_V1} ${PID_V2}
