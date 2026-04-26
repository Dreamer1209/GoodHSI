---
name: GoodHSI 浅分类/深去噪方案
description: 2026-04-20 讨论定稿的 GoodHSI 第一性原理重构：用浅层特征做噪声分类、用深层（全部）特征做去噪修正，从结构上解耦多任务冲突。2026-04-21 定位升级为"论文核心 contribution"
type: project
originSessionId: d7299286-ce99-4acc-8fe9-b6216c390413
---
**方案重要性升级**(2026-04-21):经对比 IDR/AirNet/PromptIR 后确认,**这是 GoodHSI 唯一真正方法论贡献**(其他如 flow-matching、HSI 适配、显式分类头都是支撑性创新)。不成立 = 论文降级为 workshop。

---

**当前 GoodHSI 真实架构**(`/data/user/ywen196/code1/GoodHSI/code/`):
- 主路径:DualSpectralAdapter → **SS-UNet Backbone(18.68M)** → `corr_pred = backbone_out` → SpectralDecoder → reconstructed
- 旁路:noise_feat → NoiseSpatialEncoder → z_n → DegradationClassifier (12 类);z_n 通过 AdaLN-Zero 条件化 backbone
- 整模型 **20.39M**(不是我之前错说的 5M;README 数字仍过时需改)
- **没有** G_space / G_spec 双轨头(v1 残留已于 2026-04-21 清除)
- 损失:`L = L_recon (Charbonnier) + w_sam·L_sam + α·w_noise·L_noise`

**核心方案**(2026-04-20 与用户共同推导):
噪声分类(DegradationClassifier, 12 类)与去噪重建在同一骨干上**梯度目标对立**:
- 去噪需要特征对噪声**不变**(丢弃噪声信息,恢复 clean 信号)
- 分类需要特征对噪声**敏感**(保留噪声判别性信息)

**第一性原理上的根因**:两个任务对"特征应该保留什么"的要求完全相反。当前 v2 虽然把分类挂在独立 noise_feat 路径上,但:
- adapter 的 CWPE 和 mixing matrix **是两路共享**的
- z_n 通过 AdaLN-Zero **回注 backbone**
→ 仍有间接梯度耦合。

**解决方案 —— 按网络深度进行任务分离**:
- **浅层特征 → 分类**:噪声类型由低级统计特征即可判别(高斯噪声=高频各向同性、条纹=周期方向、模糊=低通、死像素=冲激、spectral smooth=光谱低通),这些信号在 adapter 输出或 backbone 第 1 层仍完整保留;越深越被"洗掉"
- **深层特征 → 去噪**:去噪需要语义/空间/光谱上下文,让深层 block 专注建模 clean prior
- **级联耦合**:浅层分类产生的 z_n 继续通过 AdaLN-Zero 注入深层,作为"已知什么噪声 → 条件化去噪"

---

**重要讨论纪要**(2026-04-21):

1. **第一次 ablation 方向错了**:我一开始写的 `ablation_tap_point.py` 测"noise-path 深度",那是错的 —— 没有真正测"Joint 训练下浅层分类 vs 深层去噪"的**核心假设**。
2. **正确的 v3 消融设计**:
   - 输入统一 = degraded 图像(单输入,推理训练一致)
   - 共享主干 adapter → SS-UNet backbone
   - 双任务头:去噪(全层 corr_pred + decoder)+ 分类(A/B/C tap)
   - 联合 loss:`L = L_recon + α·L_cls`
   - **必报梯度冲突 cosine** 作为直接证据
3. **用 noise_pattern = degraded − clean 作分类输入是作弊**:
   - 推理时需要 clean 不可得,只能靠 recon 估计
   - 绕开了梯度冲突的核心测试,不能证明"浅/深"假设
4. **(c) 强标准 vs 其他可能性**:
   - 若 Joint 三任务在所有任务上 > STL → 强 claim 成立
   - 若只一好一坏 → (b) 中等 claim(不可用,用户拒绝)
   - 若都更差 → 冲突存在,回到结构解耦(就是这个方案)
5. **IDR 类似但非等同**:IDR 用 PCA routing + prior hub,没有 BCE 分类头,**没做 MTL 梯度冲突分析**。这是我们的切入点。

---

**How to apply**(下次继续此工作时的落地点):

- **不要再改 noise-path 消融代码**(`ablation_tap_point.py` 的 v2 设计是错的方向)
- 先搭 Phase 0 的两个 STL baseline(T1 only, T2 only,在 ICVL 上)
- 再搭 naive Joint(无解耦)看是否真有冲突
- 有冲突才写 Phase 1 的浅/深消融:
  - 实现位置:在 [dpp_model.py](code1/GoodHSI/code/models/dpp_model.py) 中加一个 `cls_tap: str` 参数(默认 "block1"),在 forward 中按 tap 位置从 backbone 中间取特征送分类头
  - SS-UNet 的 tap 点候选:adapter 输出 / encoder level-0 出 / encoder level-1 出 / 多尺度 concat
  - **建议给 z_n 加 detach**,避免分类梯度绕经 z_n 污染深层
  - **必须实现梯度 cosine 测量** —— 每 N 步调用 `torch.autograd.grad(L_cls)` 和 `torch.autograd.grad(L_recon)` 在共享层上,算余弦
- 判断成功指标:L_cls 开启后 L_recon 不回升 + F1 ≥ STL 水平 + 梯度 cosine 由负转正
