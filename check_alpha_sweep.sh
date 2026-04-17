#!/bin/bash
# check_alpha_sweep.sh — V2 α sweep 状态 + 关键指标对比
cd "$(dirname "$0")"
BASE=experiments/ablation_v2_alpha_sweep
CFGS=(alpha1 alpha2 alpha4 alpha8)

echo "=================================================================="
echo " GPU STATUS"
echo "=================================================================="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

echo ""
echo "=================================================================="
echo " RUNNING PROCESSES"
echo "=================================================================="
ps aux | grep ablation_noise_head.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}' || echo "(none)"

echo ""
echo "=================================================================="
echo " PROGRESS (last epoch line)"
echo "=================================================================="
for name in "${CFGS[@]}"; do
    f="$BASE/$name/nohup.out"
    if [ -f "$f" ]; then
        last=$(grep -E '^\[Epoch' "$f" | tail -n 1)
        printf "  %-10s  %s\n" "$name" "$last"
    else
        printf "  %-10s  (not started)\n" "$name"
    fi
done

echo ""
echo "=================================================================="
echo " LAST EPOCH METRICS (V2 regression)"
echo "=================================================================="
# CSV cols: epoch, train_loss, val_loss, f1_macro, f1_micro, f1_macro_best,
#           f1_best_thr, ap_macro, ood_auc, f1_clean, f1_known, f1_mixed,
#           f1_ood, mae_full, mae_known, mae_resid, epoch_time_s
printf "  %-8s  %-4s  %-7s  %-7s  %-7s  %-7s  %-7s  %-7s  %-7s\n" \
    "cfg" "ep" "train" "val" "F1@.05" "F1_best" "AP" "OOD-AUC" "MAE"
printf "  %-8s  %-4s  %-7s  %-7s  %-7s  %-7s  %-7s  %-7s  %-7s\n" \
    "--------" "----" "-------" "-------" "-------" "-------" "-------" "-------" "-------"
for name in "${CFGS[@]}"; do
    csv="$BASE/$name/metrics.csv"
    if [ -f "$csv" ] && [ $(wc -l <"$csv") -gt 1 ]; then
        line=$(tail -n 1 "$csv")
        IFS=',' read -r ep tl vl f1m f1mic f1mb f1bt apm auc _f1c _f1k _f1m2 _f1o mae_full _mae_k _mae_r _t <<< "$line"
        printf "  %-8s  %-4s  %-7s  %-7s  %-7s  %-7s  %-7s  %-7s  %-7s\n" \
            "$name" "$ep" "$tl" "$vl" "$f1m" "$f1mb" "$apm" "$auc" "$mae_full"
    else
        printf "  %-8s  (no csv yet)\n" "$name"
    fi
done

echo ""
echo "=================================================================="
echo " BEST AP_MACRO SO FAR (最关键指标, 阈值无关)"
echo "=================================================================="
printf "  %-8s  %-10s  %-10s  %-10s  %-10s\n" "cfg" "best_AP" "@ep" "F1_best" "OOD-AUC"
for name in "${CFGS[@]}"; do
    csv="$BASE/$name/metrics.csv"
    if [ -f "$csv" ] && [ $(wc -l <"$csv") -gt 1 ]; then
        # AP is column 8, f1_macro_best col 6, ood_auc col 9
        best=$(awk -F',' 'NR>1 && $8+0 > m {m=$8+0; e=$1; fb=$6; au=$9} END {if(m>0) printf "%.4f %d %.4f %.4f", m, e, fb, au}' "$csv")
        if [ -n "$best" ]; then
            read -r bap be fb au <<< "$best"
            printf "  %-8s  %-10s  %-10s  %-10s  %-10s\n" "$name" "$bap" "$be" "$fb" "$au"
        fi
    fi
done
echo ""
