# PPUG Rapid Validation — Final Results

**Date**: 2026-04-24
**Runtime**: ~3 hours (design + implementation + 3 sweep rounds + diagnostics)
**Compute**: 2000 patches (100 HSI × 20), 20 epochs, 4 GPUs parallel, 3 seeds each

---

## Verdict: **Hypothesis NOT Validated**

In this rapid regime, **physics-based AbS generators do NOT outperform a simple baseline CNN** on smile/keystone classification.

| Model | macro F1 | smile | keystone | blur | params |
|---|---|---|---|---|---|
| baseline_cls (no AbS) | **0.520 ± 0.008** | 0.309 ± 0.015 | 0.239 ± 0.009 | 0.557 | 0.35M |
| abs_residual (v4-like) | 0.516 ± 0.010 | **0.313 ± 0.017** | **0.246 ± 0.020** | 0.534 | 0.44M |
| ppug_learned (12 CNN gens) | 0.433 ± 0.007 | 0.249 ± 0.052 | 0.264 ± 0.042 | 0.366 | 0.84M |
| **ppug_physics (main)** | 0.495 ± 0.013 | 0.301 ± 0.007 | 0.182 ± 0.130 | 0.341 | 0.69M |
| ppug_physics + oracle x̂ | 0.480 ± 0.028 | 0.29 ± 0.01 | 0.30 ± 0.01 | — | — |
| *mamba+ tuned50 (full 50ep/11k)* | *0.826* | *0.522* | *0.377* | *0.881* | *0.6M* |

### Hypothesis test outcomes
- **H1** (smile ≥ 0.70 absolute): **FAIL** (0.30)
- **H2** (physics > learned by ≥ 0.15 on smile+keystone): **FAIL** (sum = -0.03)
- **H3** (macro F1 not collapsed): **PASS** (0.495 vs 0.520 baseline, Δ=0.025)

---

## What We Actually Learned

### 1. The AbS signal IS directionally correct

Diagnostic on best ppug_physics (`ep≈16`, val batch of 64):

| Class | MSE(active) | MSE(inactive) | ratio |
|---|---|---|---|
| smile | 0.00013 | 0.00091 | **7×** |
| keystone | 0.00016 | 0.00096 | **6×** |
| blur | 0.00383 | 0.01252 | 3.3× |
| poisson | 0.59 | 3.66 | 6.2× |
| impulse | 0.04 | 2.70 | 68× |
| **illumination** | 0.00131 | 0.00028 | **-4.7× (BAD)** |

**Finding**: 11/12 classes have correct MSE ordering (active ≤ inactive). Only illumination is wrong-sign.

### 2. The per-class MSE scale gap blows up a naive z-score

Initial implementation used per-sample z-score across K classes. With noise-class MSE ~ O(1) and smile MSE ~ O(0.001), the std is dominated by noise, and smile's correct ordering gets drowned.

**Fix**: per-class BatchNorm on log-MSE. Moved macro F1 from 0.37 → 0.50.

### 3. The param predictor collapses to population mean

Even after training:

| Class | pred μ ± σ | true μ ± σ | per-sample error |
|---|---|---|---|
| smile δ | **0.571 ± 0.021** | 0.541 ± **0.334** | **0.30** (huge) |
| keystone δ | **0.507 ± 0.019** | 0.471 ± **0.294** | **0.27** |
| blur σ | 2.706 ± 0.212 | 2.657 ± 1.221 | 1.14 |

**Predictor learns the POPULATION MEAN, not per-sample values**. std(pred) ≈ 0.02 vs std(true) ≈ 0.3. Root cause: it sees `g = mean(deg_feat)` — a GAP-pooled feature that discards the spatial information needed to estimate a shift parameter.

### 4. Cascade masking is real but not the core blocker

When k_active in cascade [k_active, k_other, k_other'], MSE(G_k(x̂), y) is dominated by the OTHER active degradations, not k's specific signature. But even with cascade=1 and oracle x̂, PPUG still matched, not beat, baseline.

### 5. The denoiser doesn't denoise

Trained model x_hat: RMSE(clean)=0.118, RMSE(y)=0.024. x̂ is much closer to y than clean — denoiser is outputting near-identity. Suggests `lam_denoise=0.3` too low, but fixing it to oracle didn't meaningfully help either.

---

## Why the hypothesis failed (my read)

The PPUG design requires **THREE things** to co-work:
1. A good denoiser so x̂ ≈ clean (so generators operate from the right base)
2. A predictor that outputs PER-SAMPLE correct physics parameters
3. An MSE normalization that surfaces small class-specific signals

**Only (3) succeeded.** (1) stays stuck near identity, (2) collapses to population mean. Without (2) especially, per-sample discrimination is lost — which is exactly what classification needs.

The concept (Grenander analysis-by-synthesis) is sound in theory. But the engineering substrate — GAP-pooled feature → MLP → scalar physics parameter — loses the spatial information that makes sub-pixel shifts estimable.

To make PPUG work, the predictor itself would need to solve a sub-pixel shift regression problem per sample. At that point, the "physics op" is the tail wagging the dog — a proper sub-pixel estimator is already solving most of the classification by itself.

---

## Recommendations

### What NOT to pursue (this experiment shuts these down)
- ❌ PPUG as-designed — mid-range identity init + GAP-pooled predictor + MSE ranking. Tried 3 seeds, oracle denoiser, per-class BN. Does not beat baseline.
- ❌ Simple learned per-class generators (grouped CNN) — worst performer (macro 0.43).

### What the evidence points toward
1. **Architecture-first fixes for smile/keystone** ←  most promising
   - CoordConv (position channels) — known to break CNN translation equivariance
   - Fourier feature layers — sub-pixel info is phase-encoded
   - **Inter-band difference as input** — `y[:, λ+1] - y[:, λ]` directly exposes the wavelength-dependent shift signature that defines smile/keystone
2. **Dedicated sub-pixel shift regression head**
   - Train a small network to regress (δ_smile, δ_keystone) jointly from `y`
   - Use its prediction as an auxiliary feature in a standard classifier
   - This bypasses the generator-MSE detour
3. **Scale up before declaring AbS dead**
   - Full 11k patches × 50 epochs (not 2k × 20)
   - Stronger backbone (MambaHSI+)
   - BUT: oracle test already plateaued, so scale is unlikely to lift the fundamental predictor-collapse issue

### Concrete next step I'd recommend
**Sub-pixel shift regressor + baseline fusion.**
```
shift_head(y) → (δ̂_smile, δ̂_keystone) ∈ ℝ²
cls = standard_classifier(concat(y, [δ̂ as extra features]))
```
Train with both BCE and auxiliary `L = ||δ̂ - δ_true||²` supervision on active samples. This leverages the ground-truth parameters we have in data pipeline WITHOUT the AbS overhead.

---

## Artifacts

- **Code**: `/hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/rapid_validation/code/`
  - `data.py`, `physics_ops.py`, `models.py`, `train.py`, `run_all.py`, `analyze.py`, `diagnose.py`, `smoke_test.py`
- **Cache**: `experiments/cache_samples.npz` (2000 × 31 × 64 × 64), `cache_cascade1.npz`
- **Per-run history**: `experiments/{config}_s{0,1,2}/history.json`
- **Summary CSV**: `experiments/summary.csv`
- **Smoke test verified**: physics ops match scipy reference to 5 decimals
- **Training stable**: no NaN, all 12 seeds + oracle + cascade=1 runs completed
