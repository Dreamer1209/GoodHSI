# ICVL Baselines — SOTA Benchmark Record

Seven SOTA restoration models trained from scratch on the 40-scene ICVL test split under the 12-operator composite degradation protocol. Per-image metrics come from `ablation_sota/experiments/<model>/eval/per_image.csv`. GoodHSI (our own model) is **excluded** — this document is the clean baseline snapshot.

|                         |       |
| ----------------------- | ----- |
| Baselines evaluated     | **7** |
| Test scenes             | **40** |
| Degradation operators   | **12** |
| Max cascade depth       | **3** |

---

## 1. Overall Leaderboard

| # | Model    | Family | Core arch                          | PSNR ↑  | SSIM ↑  | SAM ↓ | ΔPSNR vs input |
| - | -------- | ------ | ---------------------------------- | ------- | ------- | ----- | -------------- |
| 1 | **swinir**   | RGB | Swin Transformer                       | 38.736 | 0.9265 | 3.75 | **+9.446** |
| 2 | **promptir** | RGB | Restormer + Prompt bank                | 38.324 | 0.9237 | 5.01 | +9.033 |
| 3 | **mphsir**   | HSI | Multi-Prompt + CLIP                    | 37.860 | 0.9110 | 4.83 | +8.570 |
| 4 | **sst**      | HSI | Spatial-Spectral Transformer           | 36.999 | 0.9086 | 4.73 | +7.709 |
| 5 | **scunet**   | RGB | Swin-Conv U-Net                        | 36.324 | 0.9096 | 4.57 | +7.033 |
| 6 | **nafnet**   | RGB | Non-linearity-free ConvNet             | 35.697 | 0.8520 | 7.07 | +6.407 |
| 7 | **hirdiff**  | HSI | Conditional DDPM (SR3 UNet)            | 31.239 | 0.8474 | 8.09 | +1.949 |

Top two are both RGB-family transformers adapted to 31 channels. The best HSI-native architecture (MP-HSIR) comes 3rd, ~0.5 dB behind PromptIR. HIR-Diff is ~7 dB behind the top — diffusion is at a clear disadvantage on single-image HSI restoration when trained from scratch under this protocol.

---

## 2. Architecture Summary

| Model    | Venue         | Core block                                     | Residual structure            | Task conditioning                      |
| -------- | ------------- | ---------------------------------------------- | ----------------------------- | -------------------------------------- |
| swinir   | ICCV 2021     | RSTB × 6 (Swin MSA + Shifted W-MSA)            | long global skip              | implicit (attention)                   |
| promptir | NeurIPS 2023  | Restormer U-Net (MDTA + GDFN)                  | per-block + long skip         | learnable prompt bank (N=5)            |
| mphsir   | 2024          | Restormer-style + multi-prompt + CLIP          | per-block                     | CLIP text + learnable prompts          |
| sst      | AAAI 2023     | Spatial-Spectral Transformer blocks            | per-block                     | implicit (spectral attention)          |
| scunet   | MIR 2023      | Swin + Conv hybrid U-Net                       | U-Net skip                    | none                                   |
| nafnet   | ECCV 2022     | SimpleGate + LayerNorm-free ConvNet            | per-block + long skip         | none                                   |
| hirdiff  | 2024          | Conditional DDPM, SR3-style UNet, x0-pred      | diffusion sampling (20 steps) | timestep + degraded as condition       |

### SwinIR — rank 1 (38.74 dB)

**6 × RSTB**, each = 6 Swin Transformer layers with alternating window and shifted-window self-attention, plus a long input→output residual.

Wins **8 / 12** operators, including every noise-type (gaussian / poisson / impulse / stripe / dead_pixels) and the sparse-band band_dropout. Residual learning is textbook-fit for additive corruption.

Config: `embed_dim=180, depths=(6,6,6,6,6,6), window_size=8, mlp_ratio=2`

### PromptIR — rank 2 (38.32 dB)

Restormer U-Net (channel-wise MDTA attention + GDFN feed-forward) with a **learnable prompt bank** injected at each decoder stage. Prompts act as a soft degradation classifier, no GT label required.

Wins the **"needs-to-know-which-degradation"** operators: `keystone`, `downscale`, `gaussian_blur`, `spectral_smooth` — exactly where MDTA + prompt shine.

Config: `dim=48, num_blocks=(4,6,6,8), heads=(1,2,4,8), ffn=2.66`

---

## 3. Per-Operator × Per-Model PSNR (dB)

Composite scenes contribute to every operator they contain; *N* = count of test scenes touching that operator. Values are mean PSNR per operator bucket.

| Operator (N)          | Input | swinir | promptir | mphsir | sst    | scunet | nafnet | hirdiff |
| --------------------- | ----- | ------ | -------- | ------ | ------ | ------ | ------ | ------- |
| gaussian_blur (8)     | 29.59 | 34.96  | **35.13** | 34.59 | 33.81 | 33.91 | 32.54 | 30.13   |
| downscale (8)         | 30.95 | 34.01  | **35.29** | 33.61 | 33.26 | 33.56 | 33.04 | 31.45   |
| illumination (8)      | 22.90 | 33.47  | 33.52    | **33.58** | 33.17 | 32.36 | 32.14 | 28.46 |
| gaussian_noise (6)    | 23.64 | **37.03** | 35.81 | 35.40  | 35.31 | 36.45 | 31.93 | 30.53   |
| poisson_noise (5)     | 15.41 | **31.58** | 30.96 | 30.36  | 30.02 | 31.42 | 25.87 | 28.12   |
| dead_pixels (7)       | 28.68 | **39.05** | 38.03 | 37.94  | 37.55 | 36.25 | 35.69 | 31.51   |
| stripe_noise (8)      | 31.50 | **41.81** | 41.45 | 40.22  | 38.98 | 38.78 | 38.70 | 32.45   |
| impulse_noise (5)     | 21.20 | **33.61** | 33.19 | 31.89  | 31.32 | 31.26 | 30.53 | 27.18   |
| band_dropout (4)      | 34.83 | **45.20** | 42.44 | 42.59  | 40.61 | 39.35 | 41.12 | 30.99   |
| spectral_smooth (4)   | 23.67 | 31.84  | **31.86** | 31.08 | 29.66 | 31.66 | 29.32 | 25.47   |
| smile (12)            | 35.68 | **39.14** | 38.97 | 38.56  | 37.44 | 36.75 | 36.88 | 32.64   |
| keystone (4)          | 39.46 | 39.65  | **40.72** | 39.47 | 39.25 | 37.38 | 38.50 | 33.51   |

### Per-Operator Winner

| Operator        | Winner   | Winner PSNR | Input PSNR | Lift    |
| --------------- | -------- | ----------- | ---------- | ------- |
| gaussian_blur   | promptir | 35.12       | 29.59      | +5.53   |
| downscale       | promptir | 35.29       | 30.95      | +4.34   |
| illumination    | mphsir   | 33.58       | 22.90      | **+10.68** |
| gaussian_noise  | swinir   | 37.03       | 23.64      | **+13.39** |
| poisson_noise   | swinir   | 31.58       | 15.41      | **+16.17** |
| dead_pixels     | swinir   | 39.05       | 28.68      | +10.37  |
| stripe_noise    | swinir   | 41.81       | 31.50      | +10.31  |
| impulse_noise   | swinir   | 33.61       | 21.20      | +12.41  |
| band_dropout    | swinir   | 45.20       | 34.83      | +10.37  |
| spectral_smooth | promptir | 31.86       | 23.67      | +8.19   |
| smile           | swinir   | 39.14       | 35.68      | +3.46   |
| keystone        | promptir | 40.72       | 39.46      | +1.26   |

|                    |        |
| ------------------ | ------ |
| SwinIR wins        | **8 / 12** |
| PromptIR wins      | 3 / 12 |
| MP-HSIR wins       | 1 / 12 |

The only operator where a dedicated HSI-native arch (MP-HSIR) beats the RGB pair is `illumination` — a truly spectral degradation where CLIP + spectral prompts help identify the global shift. Everything else is won by SwinIR (pure residual learning) or PromptIR (prompt-conditioned MDTA).

---

## 4. Cascade Complexity Sensitivity

### Absolute PSNR (dB) at each cascade depth

| Cascade        | swinir | promptir | mphsir | sst   | scunet | nafnet | hirdiff |
| -------------- | ------ | -------- | ------ | ----- | ------ | ------ | ------- |
| 1 op (n=16)    | 43.83  | 43.15    | 43.09  | 41.76 | 39.67  | 40.22  | 32.63   |
| 2 ops (n=9)    | 37.11  | 36.16    | 35.98  | 35.69 | 35.60  | 33.74  | 32.54   |
| 3 ops (n=15)   | 34.28  | **34.48** | 33.41 | 32.71 | 33.19  | 32.05  | 28.98   |

### ΔPSNR vs degraded input at each cascade depth

| Cascade | swinir  | promptir | mphsir  | sst     | scunet | nafnet | hirdiff |
| ------- | ------- | -------- | ------- | ------- | ------ | ------ | ------- |
| 1 op    | +13.51  | +12.83   | +12.77  | +11.43  | +9.34  | +9.89  | +2.30   |
| 2 ops   | +6.08   | +5.12    | +4.94   | +4.65   | +4.56  | +2.70  | +1.50   |
| 3 ops   | +7.14   | **+7.34** | +6.27  | +5.57   | +6.05  | +4.91  | +1.84   |

At 1 op, the top 4 models cluster within 2 dB and deliver +11~13 dB lift. At 3 ops, the field compresses: PromptIR edges SwinIR (34.48 vs 34.28) and delivers the largest absolute lift (+7.34). HIR-Diff barely helps at any depth (+1.8~2.3).

---

## 5. Key Takeaways

### What wins on this benchmark

1. **Residual learning** — both top models predict corrections, not absolute images. This single design choice explains most of the 4–7 dB gap to non-residual architectures.
2. **Task conditioning** — PromptIR's prompt bank is a train-time-consistent, inference-available signal; HIR-Diff's condition path (degraded + timestep) is too diffuse to compete on single-image.
3. **Attention over channels** — MDTA (PromptIR) and Swin MSA (SwinIR) both mix spectral info in different ways; pure spatial convnets (NAFNet, SCUNet) lag by 2–3 dB on spectral ops.
4. **Training recipe uniformity** — all top models use a single L1 pass. No schedulers, no progressive mixing, no separate LR groups.

### What underperforms

- **HIR-Diff** (31.24 dB). Conditional DDPM trained from scratch on 31-ch HSI at 128² patches is starved for data — the prior needs millions of samples to match a deterministic regressor. 20-step sampling also caps fidelity.
- **NAFNet** (35.70 dB). SimpleGate conv blocks have no spectral attention, so it struggles on `poisson_noise` (25.87 dB, last) and `gaussian_noise` (31.93, last).
- **SCUNet** (36.32 dB). Hybrid Swin+Conv U-Net is solid but non-residual output makes it lose ~1 dB to the long-skip transformers.

---

## Reproduction

```bash
bash ablation_sota/scripts/run_one.sh <model>
```

Aggregated summary at `ablation_sota/experiments/results.md`.
