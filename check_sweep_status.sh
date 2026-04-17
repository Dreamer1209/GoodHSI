#!/bin/bash
# check_sweep_status.sh — 一眼看 4 路 sweep 进度 + 横向对比
cd "$(dirname "$0")"
BASE=experiments/ablation_arch_sweep

echo "=================================================================="
echo " GPU STATUS"
echo "=================================================================="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

echo ""
echo "=================================================================="
echo " RUNNING ABLATION PROCESSES"
echo "=================================================================="
ps aux | grep ablation_noise_head.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}' || echo "(none)"

echo ""
echo "=================================================================="
echo " PROGRESS (last line each)"
echo "=================================================================="
for name in A_baseline B_posdyn C_specstats D_combo; do
    nohup_f="$BASE/$name/nohup.out"
    if [ -f "$nohup_f" ]; then
        last=$(grep -E '^\[(Train|Epoch)' "$nohup_f" | tail -n 1)
        printf "  %-14s  %s\n" "$name" "$last"
    else
        printf "  %-14s  (not started)\n" "$name"
    fi
done

echo ""
echo "=================================================================="
echo " CURRENT METRICS TABLE (last epoch of each)"
echo "=================================================================="
printf "  %-14s  %-6s  %-9s  %-9s  %-9s  %-9s  %-9s\n" \
    "config" "epoch" "train" "val" "F1_mac" "F1_known" "OOD-AUC"
printf "  %-14s  %-6s  %-9s  %-9s  %-9s  %-9s  %-9s\n" \
    "--------------" "------" "---------" "---------" "---------" "---------" "---------"
for name in A_baseline B_posdyn C_specstats D_combo; do
    csv="$BASE/$name/metrics.csv"
    if [ -f "$csv" ]; then
        line=$(tail -n 1 "$csv")
        IFS=',' read -r ep tl vl f1m f1mic auc f1c f1k f1m2 f1o _ _ _ _ <<< "$line"
        printf "  %-14s  %-6s  %-9s  %-9s  %-9s  %-9s  %-9s\n" \
            "$name" "$ep" "$tl" "$vl" "$f1m" "$f1k" "$auc"
    else
        printf "  %-14s  (no csv yet)\n" "$name"
    fi
done

echo ""
echo "=================================================================="
echo " BEST F1_MACRO SO FAR (entire history)"
echo "=================================================================="
printf "  %-14s  %-10s  %-10s  %-10s\n" "config" "best_F1" "@epoch" "best_AUC"
for name in A_baseline B_posdyn C_specstats D_combo; do
    csv="$BASE/$name/metrics.csv"
    if [ -f "$csv" ]; then
        # skip header, find max f1_macro (column 4)
        best=$(awk -F',' 'NR>1 && $4>m {m=$4; e=$1; a=$6} END {if(m){printf "%.4f %d %.4f", m, e, a}}' "$csv")
        if [ -n "$best" ]; then
            read -r bf be ba <<< "$best"
            printf "  %-14s  %-10s  %-10s  %-10s\n" "$name" "$bf" "$be" "$ba"
        fi
    fi
done
echo ""
