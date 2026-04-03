# 将 Flow Matching 融入 DPP — 实现方案 (v2)

## 为什么 Flow Matching 比 DDPM 更适合

### 数学等价性：Equivariant Loss ⊂ Flow Matching Loss

```
Flow Matching (Optimal Transport CFM):
  路径:    x_t = (1-t) · x_0 + t · x_1        (x_0=退化, x_1=干净)
  速度:    v_t = x_1 - x_0 = clean - degraded
  损失:    ||v_θ(x_t, t) - v_t||²

原始 DPP Equivariant Loss:
  预测:    z_clean_pred = z_deg - g_space - g_spec
  损失:    ||z_clean - z_clean_pred||² = ||(g_space + g_spec) - (z_deg - z_clean)||²
  
等价关系:
  v_t = clean - degraded = -(degradation residual)
  g_space + g_spec ≈ degraded - clean = -v_t
  
  → 原始等变 Loss 就是 Flow Matching Loss 在 t=1 的特例！
```

> [!TIP]
> **原 DPP 只在 t=1 (完全退化) 处监督。FM 将监督推广到 t∈[0,1] 的连续退化谱上。**
> 这意味着模型不仅学会处理"完全退化"，还学会处理"部分退化"——对质量评估更有意义。

### FM vs DDPM 的优势

| | DDPM | Flow Matching |
|:--|:--|:--|
| 数学复杂度 | β调度 + αbar + 复杂推导 | 线性插值，极简 |
| 与 DPP 的联系 | 弱（需要重新推导） | **等变 Loss 是 FM 的特例** |
| 采样速度 | 需要 1000 步 | OT 路径更直，少步即可 |
| 实现改动 | 大（需要噪声调度器） | 小（核心只加 t 条件） |
| 论文故事 | "借用 diffusion" | **"推广等变框架到连续退化谱"** |

---

## 核心设计

### 训练流水线

```
1. 从 dataset 获取 (clean, degraded)
2. 计算退化残差: d = degraded - clean
3. 混合噪声策略: 
     p_phys → noise = d (物理退化)
     p_rand → noise = ε ~ N(0,σ·I)  (随机噪声)
     p_blend → noise = λ·d + (1-λ)·ε  (混合)
4. 构造 x_0 = clean + noise  (退化端点)
5. 采样 t ~ U(0,1)
6. 线性插值: x_t = (1-t)·x_0 + t·clean = clean + (1-t)·noise
7. 通过模型: v_pred = Adapter → Backbone(x_t, t) → Heads → g_space + g_spec
8. 目标速度: v_target = clean - x_0 = -noise
9. Loss: ||v_pred - v_target||² + β·L_ortho + γ·L_cls
```

> [!IMPORTANT]
> **t=1 时 x_t = clean**，模型应输出零向量（干净图无需修复）。
> **t=0 时 x_t = degraded/noisy**，模型应输出完整退化残差。
> 推理时，对测试图取 t=0（假设未知退化程度），‖v_pred‖ = 质量分数。

---

## Proposed Changes

### Flow Matching 调度器

#### [NEW] [flow_matching.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/flow_matching.py)

```python
class FlowMatchingScheduler:
    """OT-CFM 调度器 (极简实现)。"""
    
    def interpolate(self, x_clean, x_noisy, t):
        """线性插值: x_t = (1-t)·x_noisy + t·x_clean"""
        t = t[:, None, None, None]  # [B,1,1,1]
        return (1 - t) * x_noisy + t * x_clean
    
    def target_velocity(self, x_clean, x_noisy):
        """目标速度: v = x_clean - x_noisy"""
        return x_clean - x_noisy

class MixedNoiseSampler:
    """混合噪声: 物理退化 + 随机高斯。"""
    def sample(self, clean, degraded):
        d_phys = degraded - clean
        eps = torch.randn_like(clean) * d_phys.std()
        # 按概率选择 noise 类型
        ...
```

---

#### [NEW] [timestep_embed.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/timestep_embed.py)

Sinusoidal 时间步嵌入 + MLP，输出 `[B, channels]`。

---

#### [MODIFY] [backbone.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/backbone.py)

PIEBlock 加入 AdaGN 时间步条件注入：
```python
# norm 后通过 t_emb 生成 scale, shift 调制特征
h = norm(fused)
scale, shift = ada_gn(t_emb).chunk(2, dim=-1)
h = h * (1 + scale[...,None,None]) + shift[...,None,None]
```

---

#### [MODIFY] [dpp_model.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/dpp_model.py)

- `forward(x, wavelengths, t=None)` — 增加可选 t 参数
- 新增 `flow_matching_step(clean, degraded, wavelengths)` 方法

---

#### [MODIFY] [equivariant_loss.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/losses/equivariant_loss.py)

新增 `FlowMatchingLoss`：
```
L = ||v_target - (g_space + g_spec)||² + β·|cos(g_space, g_spec)| + γ·BCE
```

---

#### [MODIFY] [train.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/train.py) / [default.yaml](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/configs/default.yaml) / [dataset.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/data/dataset.py)

训练循环改为 FM 模式，配置新增 `flow_matching` 段，dataset 增加残差输出。

---

## Verification Plan

1. 单元测试: FlowMatchingScheduler 插值正确性（t=0 → noisy, t=1 → clean）
2. 单元测试: 修改后 backbone 接受 t_emb 前向传播
3. 梯度回传测试: loss.backward() 无 NaN
4. Dry-run 训练: 1 epoch 跑通
5. 对比消融: FM loss vs 原 equivariant loss 的收敛速度
