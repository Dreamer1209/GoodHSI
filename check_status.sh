
#!/bin/bash
# check_status.sh — 一键查看所有运行状态
ROOT=/hpc2hdd/home/ywen196/code1/GoodHSI
cd "${ROOT}"

echo "=================================================================="
echo " GPU STATUS"
echo "=================================================================="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader

echo
echo "=================================================================="
echo " RUNNING PROCESSES"
echo "=================================================================="
echo "Ablation (ablation_noise_head.py):"
pgrep -af 'ablation_noise_head.py' | head -4
echo
echo "Watchdog (auto_keep_gpu.sh):"
pgrep -af 'auto_keep_gpu' | head -4
echo
echo "GPU Keeper (gpu_keeper.py):"
pgrep -af 'gpu_keeper.py' | head -4

echo
echo "=================================================================="
echo " BCE PROGRESS (last 8 lines)"
echo "=================================================================="
tail -8 experiments/ablation_noise_head/bce/nohup.out

echo
echo "=================================================================="
echo " REGRESSION PROGRESS (last 8 lines)"
echo "=================================================================="
tail -8 experiments/ablation_noise_head/regression/nohup.out

echo
echo "=================================================================="
echo " METRICS CSV (BCE vs REG)"
echo "=================================================================="
if [ -s experiments/ablation_noise_head/bce/metrics.csv ]; then
    echo "--- BCE ---"
    cat experiments/ablation_noise_head/bce/metrics.csv
fi
if [ -s experiments/ablation_noise_head/regression/metrics.csv ]; then
    echo "--- REG ---"
    cat experiments/ablation_noise_head/regression/metrics.csv
fi

echo
echo "=================================================================="
echo " WATCHDOG LOG"
echo "=================================================================="
tail -5 experiments/auto_keep_gpu.log 2>/dev/null
[ -f experiments/gpu_keeper.log ] && { echo "--- GPU KEEPER ---"; tail -10 experiments/gpu_keeper.log; }
