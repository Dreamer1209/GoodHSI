---
name: GoodHSI 三任务研究目标与路线图
description: 2026-04-21 定下的研究定位：T1 分类 + T2 恢复联合训练，ICVL benchmark，(c) 强标准，分 3 阶段推进
type: project
originSessionId: d7299286-ce99-4acc-8fe9-b6216c390413
---
**研究问题**:在单一 HSI 模型上联合训练**退化类型分类 (T1) + 图像恢复 (T2)**(+ 可能的 IQA T3),通过结构性任务解耦实现"三任务相辅相成"。

**锁定的设计决定**(2026-04-21 与用户对谈定稿):

| 项 | 选择 | 含义 |
|:--|:--|:--|
| 任务集 | **T1 + T2**,T3 (IQA) 暂缓 | 先做两任务跑通,T3 需等找到 HSI-IQA 数据/策略 |
| T2 benchmark | **ICVL** 优先 | 可对标 QRNN3D / SST / Restormer |
| "三任务相辅相成" 证明标准 | **(c) 强**:Joint 在**所有**任务上必须 > STL(同架构) | 最严苛,但可证伪可证实 |
| 冲突解决机制 | **结构解耦(浅/深 tap)** | 我们独有的方法论 contribution |

**"SOTA" 一词的比较基准尚未定**(悬而未决):
- (a) 同架构 STL 基线 — 内部公平比较,学术诚实
- (b) QRNN3D/SST 等外部 SOTA — 更难,但 20M 参数级别可追
- (c) 先 (a) 再看 (b) — 推荐

**ICVL 数据路径已确定**(2026-04-21 补充):`/data/user/ywen196/code1/GoodHSI/data/basedata/icvl_data/` 下含 `mat/` (原始 MAT 文件)、`hdr/`、`assets/`。格式为 .mat,需要在 Phase 0 前做 mat→npy 转换 + 波长提取,并放到 `data/cleaned/icvl/` 与其他 5 个数据集对齐。

**三阶段路线图**:

| Phase | 目标 | 判据 | 工期估计 |
|:--|:--|:--|:--|
| **Phase 0** | 搭 STL_T1 + STL_T2 baseline(同架构、ICVL、相同退化管线) + 跑 naive Joint(无解耦)得 3 个数字 | 若 Joint > 两 STL → 直接 (c) 达成,跳过 Phase 1 | 1-2 周 |
| **Phase 1** | 浅/深 tap 解耦消融(Joint 训练下跑 A/B/C),报 F1/PSNR/∇cosine(∇L_cls vs ∇L_recon 在共享 backbone 层) | 若某 tap 同时 F1≥STL 且 PSNR≥STL → 进 Phase 2;否则考虑 PCGrad 等辅助 | 1-2 周 |
| **Phase 2** | 扩参数 / 加 gradient surgery / 多数据集泛化,对标外部 SOTA | 若接近 QRNN3D/SST 的 PSNR → 论文投 CVPR/NeurIPS;否则写 (a) 级别的 claim | 2-4 周 |

**Why** (为什么锁这套目标):
- 用户对 MTL 负结果不妥协,直接选最严标准 (c) —— 这迫使我们必须有真正的方法论贡献(浅/深)才能成功
- ICVL 是 HSI 恢复事实标准,跳不过
- T3 数据稀缺,强行加进去反而会稀释核心 claim

**How to apply**(下次接续时):
- 先解决两个悬而未决的问题(SOTA 基准 / ICVL 路径)再动代码
- 动代码时第一件事是 Phase 0 的两个 STL baseline,不要直接去写消融
- 消融代码已有(`/data/user/ywen196/code1/GoodHSI/ablation_tap_point.py`)但之前的实现方向(noise-path 深度消融)是错的 —— 重启时需重写为 **Joint 训练下的 image-path 浅深 tap 消融**,并必须加梯度冲突 cosine 测量
- 写论文/汇报时用"shallow-deep task decoupling resolves MTL gradient conflict in HSI all-in-one restoration"这个框架,别再用"三任务 SOTA"这种易被攻击的措辞
