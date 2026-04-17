#!/bin/bash
# edited: 监控 ablation_noise_head.py 全部退出后启动 gpu_keeper
# ==============================================================================
# auto_keep_gpu.sh — 等消融训练两个进程结束后, 启动 gpu_keeper 保持 50% 占用
# ==============================================================================
# 用法:
#   nohup bash auto_keep_gpu.sh > experiments/auto_keep_gpu.log 2>&1 &
# ==============================================================================

set -e
ROOT=/hpc2hdd/home/ywen196/code1/GoodHSI
PY=/hpc2hdd/home/ywen196/anaconda3/envs/spectral/bin/python
LOG_DIR=${ROOT}/experiments
mkdir -p "${LOG_DIR}"

echo "[$(date)] auto_keep_gpu started, waiting for ablation to finish..."

# 轮询等待: 每 60s 检查一次
while true; do
    N=$(pgrep -f 'ablation_noise_head.py' | wc -l)
    if [ "${N}" -eq 0 ]; then
        # 再等 20s 确保进程真的退出而不是短暂卡顿
        sleep 20
        N2=$(pgrep -f 'ablation_noise_head.py' | wc -l)
        if [ "${N2}" -eq 0 ]; then
            echo "[$(date)] ablation finished, starting gpu_keeper"
            break
        fi
    fi
    sleep 60
done

# 清理残留 stop file
rm -f /tmp/gpu_keeper.stop

# 启动 keeper
cd "${ROOT}"
exec ${PY} gpu_keeper.py \
    --gpus 0,1,2,3,4,5,6,7 \
    --util 0.50 \
    --matrix-size 4096 \
    --stop-file /tmp/gpu_keeper.stop \
    > "${LOG_DIR}/gpu_keeper.log" 2>&1
