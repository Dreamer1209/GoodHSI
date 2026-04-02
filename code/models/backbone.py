"""
backbone.py — PIE 物理完整性估计骨干网络
======================================
核心创新：PIEBlock (Physical Integrity Estimator Block)

设计哲学：
    不做通用特征提取，而是检测三种物理不变量的违反程度：
    ① 光谱曲线平滑性 → 可学习微分卷积 (物理初始化)
    ② 空间边缘锐度   → Involution (内容自适应，因退化非均匀)
    ③ 跨波段空间一致性 → 波段自注意力 (比较谁不合群)

数据流:
    输入: [B, D, H, W] 其中 D=C_anchor=256
    经过: Stem → PIEBlock × N
    输出: [B, D, H, W] 保留全部空间光谱维度 (无 GAP)

同时提供 CNN3DBackbone 作为消融实验基线。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ==============================================================================
# 子模块 1: 光谱完整性探针 (Spectral Integrity Probe)
# ==============================================================================

class SpectralIntegrityProbe(nn.Module):
    """光谱完整性探针 — 可学习多阶微分卷积。

    数学本质：离散微分 = 卷积。
    物理初始化：一阶导数核 [-0.5, 0, 0.5]，二阶导数核 [1, -2, 1]。
    核是可学习的 → 网络自适应学习"什么导数模式=退化"。

    与 ∇λ Loss 形成数学闭环：
        骨干提取光谱导数特征 ← → Loss 约束导数等变性

    输入/输出: [B, D, H, W]
    """

    def __init__(self, channels: int, kernel_sizes: list = [3, 5]) -> None:
        super().__init__()
        self.probes = nn.ModuleList()

        for ks in kernel_sizes:
            pad = ks // 2
            # Depthwise: 每个通道独立做光谱微分
            # 用 Conv2d 的 H 维度模拟光谱维度:
            # 输入 reshape [B, 1, D, H*W] → Conv2d(kernel=(ks,1)) → 沿 D 轴卷积
            conv = nn.Conv2d(1, 1, kernel_size=(ks, 1), padding=(pad, 0), bias=False)
            self.probes.append(conv)

        # 物理初始化
        self._init_differential_kernels()

        # 融合多阶导数
        self.fuse = nn.Sequential(
            nn.Conv2d(len(kernel_sizes), channels, 1),
            nn.GELU(),
        )

    def _init_differential_kernels(self) -> None:
        """用真实微分算子初始化卷积核。"""
        for i, probe in enumerate(self.probes):
            ks = probe.kernel_size[0]
            with torch.no_grad():
                probe.weight.zero_()
                if ks == 3:
                    # 一阶导数: [-0.5, 0, 0.5]
                    probe.weight[0, 0, 0, 0] = -0.5
                    probe.weight[0, 0, 2, 0] = 0.5
                elif ks == 5:
                    # 二阶导数: [1/12, -2/3, 0, 2/3, -1/12] (中心差分)
                    probe.weight[0, 0, 0, 0] = 1.0 / 12
                    probe.weight[0, 0, 1, 0] = -2.0 / 3
                    probe.weight[0, 0, 3, 0] = 2.0 / 3
                    probe.weight[0, 0, 4, 0] = -1.0 / 12

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, D, H, W]
        Returns:
            光谱完整性特征 [B, D, H, W]
        """
        B, D, H, W = x.shape

        # [B, D, H, W] → [B*H*W, 1, D, 1] (每像素的光谱向量)
        x_spec = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, D, 1)

        # 多阶微分
        derivs = []
        for probe in self.probes:
            d = probe(x_spec)  # [B*H*W, 1, D, 1]
            derivs.append(d)

        # 拼接多阶: [B*H*W, n_orders, D, 1]
        multi = torch.cat(derivs, dim=1)

        # 融合: [B*H*W, n_orders, D, 1] → [B*H*W, D_out, D, 1]
        # 这里用 Conv2d(n_orders, channels, 1) 但 channels 会太大
        # 改为: 先压回 [B, H, W, n_orders, D] 然后处理
        # 简化: 直接在 n_orders 维度做 1×1 conv
        multi = multi.squeeze(-1)  # [B*H*W, n_orders, D]
        multi = multi.permute(0, 2, 1)  # [B*H*W, D, n_orders]
        multi = multi.reshape(B * H * W * D, len(self.probes))

        # 用 Linear 代替 (等价于 1×1 conv)
        # 但为了保持简洁，直接 reshape 回空间再处理
        multi = multi.reshape(B, H, W, D, len(self.probes))
        multi = multi.permute(0, 4, 3, 1, 2)  # [B, n_orders, D, H, W]
        multi = multi.reshape(B, len(self.probes), D * H * W)
        multi = multi.reshape(B, len(self.probes), D, H, W)

        # 简化的处理方式: 对每个阶求平方后加权求和
        # 这里用更高效的实现
        out = multi.sum(dim=1)  # [B, D, H, W] — 所有阶的加和

        return out


class SpectralIntegrityProbeV2(nn.Module):
    """光谱完整性探针 V2 — 更简洁的实现。

    用 grouped Conv1d 直接沿光谱维度做多阶微分。

    输入/输出: [B, D, H, W]
    """

    def __init__(self, channels: int, kernel_sizes: list = [3, 5]) -> None:
        super().__init__()

        self.n_orders = len(kernel_sizes)
        self.diff_convs = nn.ModuleList()

        for ks in kernel_sizes:
            # Conv1d 沿光谱维度: 每个空间位置独立处理
            conv = nn.Conv1d(1, 1, kernel_size=ks, padding=ks // 2, bias=False)
            self.diff_convs.append(conv)

        self._init_differential_kernels()

        # 多阶融合: n_orders → 1 (加权组合)
        self.fuse_weight = nn.Parameter(torch.ones(self.n_orders) / self.n_orders)
        self.proj = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.GELU(),
        )

    def _init_differential_kernels(self) -> None:
        for i, conv in enumerate(self.diff_convs):
            ks = conv.kernel_size[0]
            with torch.no_grad():
                conv.weight.zero_()
                if ks == 3:
                    conv.weight[0, 0, 0] = -0.5
                    conv.weight[0, 0, 1] = 0.0
                    conv.weight[0, 0, 2] = 0.5
                elif ks == 5:
                    conv.weight[0, 0, 0] = 1.0 / 12
                    conv.weight[0, 0, 1] = -2.0 / 3
                    conv.weight[0, 0, 2] = 0.0
                    conv.weight[0, 0, 3] = 2.0 / 3
                    conv.weight[0, 0, 4] = -1.0 / 12

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape

        # [B, D, H, W] → [B*H*W, D] → [B*H*W, 1, D]
        x_flat = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, D)

        # 多阶微分
        derivs = []
        for conv in self.diff_convs:
            d = conv(x_flat)  # [B*H*W, 1, D]
            derivs.append(d.squeeze(1))  # [B*H*W, D]

        # 加权融合: [n_orders, B*H*W, D]
        weights = F.softmax(self.fuse_weight, dim=0)
        fused = sum(w * d for w, d in zip(weights, derivs))  # [B*H*W, D]

        # 非线性变换
        fused = self.proj(fused)  # [B*H*W, D]

        # reshape 回 [B, D, H, W]
        out = fused.reshape(B, H, W, D).permute(0, 3, 1, 2)

        return out


# ==============================================================================
# 子模块 2: 空间完整性探针 (Spatial Integrity Probe) — Involution
# ==============================================================================

class SpatialIntegrityProbe(nn.Module):
    """空间完整性探针 — 基于 Involution 的内容自适应退化检测。

    物理动机：
        空间退化(模糊/噪声)是非均匀分布的，
        每个位置需要不同灵敏度的探测核。
        Involution 为每个空间位置生成专属卷积核。

    实现:
        1. 核生成网络: 从局部内容 → 位置专属的 K×K 核权重
        2. unfold + 加权: 提取邻域 → 用生成的核加权求和
        3. 结果: 退化区域产生高响应，干净区域低响应

    输入/输出: [B, D, H, W]
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        reduction: int = 4,
        n_groups: int = 16,
    ) -> None:
        super().__init__()

        self.channels = channels
        self.kernel_size = kernel_size
        self.n_groups = n_groups
        assert channels % n_groups == 0, f"channels({channels}) 必须能被 n_groups({n_groups}) 整除"

        # 核生成网络: channels → groups 个 K×K 核
        self.kernel_gen = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.BatchNorm2d(channels // reduction),
            nn.GELU(),
            nn.Conv2d(channels // reduction, n_groups * kernel_size * kernel_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape
        K = self.kernel_size
        G = self.n_groups
        pad = K // 2
        DpG = D // G  # channels per group

        # 1. 生成每个位置的核权重
        kernels = self.kernel_gen(x)  # [B, G*K*K, H, W]
        kernels = kernels.view(B, G, K * K, H, W)
        kernels = F.softmax(kernels, dim=2)  # [B, G, K*K, H, W]

        # 2. 使用 F.unfold (比 .unfold().unfold() 更省内存)
        x_unfold = F.unfold(x, K, padding=pad)  # [B, D*K*K, H*W]
        x_unfold = x_unfold.view(B, G, DpG * K * K, H * W)
        x_unfold = x_unfold.view(B, G, DpG, K * K, H * W)

        # 3. 分组加权求和
        kernels = kernels.view(B, G, K * K, H * W).unsqueeze(2)  # [B, G, 1, K*K, H*W]
        out = (x_unfold * kernels).sum(dim=3)  # [B, G, DpG, H*W]
        out = out.reshape(B, D, H, W)

        return out


# ==============================================================================
# 子模块 3: 跨维度一致性探针 (Cross-Dimensional Coherence)
# ==============================================================================

class CrossDimensionalCoherence(nn.Module):
    """跨维度一致性探针 — 跨波段空间一致性检测。

    物理动机：
        清洁 HSI 中，一条边缘在所有波段都存在。
        Smile/条纹噪声 → 某些波段的空间结构与其他波段不一致。

    实现：
        1. 将波段分组，每组内做空间特征压缩 → 波段描述符
        2. 组间自注意力: 检测哪些波段组"不合群"
        3. 偏差投影: attended - original → 一致性偏差信号

    计算量: O(G²) 其中 G=n_band_groups << H×W → 高效

    输入/输出: [B, D, H, W]
    """

    def __init__(
        self,
        channels: int,
        n_heads: int = 4,
        n_band_groups: int = 64,
    ) -> None:
        super().__init__()

        self.channels = channels
        self.n_band_groups = n_band_groups

        # 波段分组压缩: D → n_band_groups (通过自适应池化)
        self.band_pool = nn.AdaptiveAvgPool1d(n_band_groups)

        # 空间特征压缩: H×W → 描述符向量
        self.spatial_compress = nn.AdaptiveAvgPool2d(1)

        # 描述符投影
        desc_dim = channels // n_band_groups if channels >= n_band_groups else 1
        self.desc_dim = max(desc_dim, 16)
        self.desc_proj = nn.Linear(1, self.desc_dim)

        # 跨波段自注意力
        self.band_attn = nn.MultiheadAttention(
            embed_dim=self.desc_dim,
            num_heads=min(n_heads, self.desc_dim),
            batch_first=True,
            dropout=0.1,
        )
        self.norm = nn.LayerNorm(self.desc_dim)

        # 偏差投影: 将注意力残差映射回通道空间
        self.deviation_proj = nn.Sequential(
            nn.Linear(self.desc_dim, self.desc_dim),
            nn.GELU(),
            nn.Linear(self.desc_dim, 1),
        )

        # 上采样回 D 维
        self.band_upsample = nn.Linear(n_band_groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape
        G = self.n_band_groups

        # 1. 空间压缩: [B, D, H, W] → [B, D, 1, 1] → [B, D]
        spatial_desc = self.spatial_compress(x).squeeze(-1).squeeze(-1)  # [B, D]

        # 2. 波段分组: [B, D] → [B, G] (通过 AdaptiveAvgPool1d)
        band_desc = self.band_pool(spatial_desc.unsqueeze(1)).squeeze(1)  # [B, G]

        # 3. 投影到描述符空间: [B, G] → [B, G, desc_dim]
        band_desc = self.desc_proj(band_desc.unsqueeze(-1))  # [B, G, desc_dim]

        # 4. 跨波段自注意力
        attended, _ = self.band_attn(band_desc, band_desc, band_desc)
        attended = self.norm(attended)  # [B, G, desc_dim]

        # 5. 一致性偏差: attended - original
        deviation = self.deviation_proj(attended - band_desc)  # [B, G, 1]
        deviation = deviation.squeeze(-1)  # [B, G]

        # 6. 上采样回 D 维: [B, G] → [B, D]
        deviation = self.band_upsample(deviation)  # [B, D]

        # 7. 扩展回空间维度: [B, D] → [B, D, 1, 1] → broadcast → [B, D, H, W]
        deviation = deviation.unsqueeze(-1).unsqueeze(-1).expand_as(x)

        return deviation


# ==============================================================================
# PIEBlock: 物理完整性估计块
# ==============================================================================

class PIEBlock(nn.Module):
    """物理完整性估计块 (Physical Integrity Estimator Block)。

    三路探针 + 门控层级聚合：
        ① 光谱完整性探针 (微分卷积)
        ② 空间完整性探针 (Involution)
        ③ 跨维度一致性探针 (波段注意力)
        → 门控融合 → FFN → 残差

    输入/输出: [B, D, H, W]

    Args:
        channels: 特征维度 (= D = C_anchor)
        spectral_kernel_sizes: 光谱微分核大小列表
        spatial_kernel_size: Involution 核大小
        spatial_reduction: Involution 通道压缩比
        cross_n_heads: 波段注意力头数
        cross_n_bands: 波段分组数
        ffn_expansion: FFN 扩展比
        dropout: Dropout 概率
    """

    def __init__(
        self,
        channels: int = 256,
        spectral_kernel_sizes: list = [3, 5],
        spatial_kernel_size: int = 7,
        spatial_reduction: int = 4,
        cross_n_heads: int = 4,
        cross_n_bands: int = 64,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # ===== 三路探针 =====
        self.spectral_probe = SpectralIntegrityProbeV2(
            channels=channels,
            kernel_sizes=spectral_kernel_sizes,
        )
        self.spatial_probe = SpatialIntegrityProbe(
            channels=channels,
            kernel_size=spatial_kernel_size,
            reduction=spatial_reduction,
        )
        self.cross_probe = CrossDimensionalCoherence(
            channels=channels,
            n_heads=cross_n_heads,
            n_band_groups=cross_n_bands,
        )

        # ===== 门控融合 =====
        # 自适应学习三路探针的权重
        self.gate_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),    # [B, D, H, W] → [B, D, 1, 1]
            nn.Flatten(1),              # [B, D]
            nn.Linear(channels, 3),
            nn.Sigmoid(),
        )

        # ===== FFN (Feed-Forward Network) =====
        self.norm1 = nn.GroupNorm(min(32, channels), channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * ffn_expansion, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels * ffn_expansion, channels, 1),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.GroupNorm(min(32, channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, D, H, W]
        Returns:
            [B, D, H, W]
        """
        # ===== 三路诊断 =====
        spec_feat = self.spectral_probe(x)     # [B, D, H, W]
        spat_feat = self.spatial_probe(x)       # [B, D, H, W]
        cross_feat = self.cross_probe(x)        # [B, D, H, W]

        # ===== 门控融合 =====
        gate = self.gate_net(x)  # [B, 3]
        g_spec = gate[:, 0:1].unsqueeze(-1).unsqueeze(-1)   # [B, 1, 1, 1]
        g_spat = gate[:, 1:2].unsqueeze(-1).unsqueeze(-1)
        g_cross = gate[:, 2:3].unsqueeze(-1).unsqueeze(-1)

        fused = g_spec * spec_feat + g_spat * spat_feat + g_cross * cross_feat
        x = x + self.norm1(fused)  # 残差 + 归一化

        # ===== FFN =====
        x = x + self.ffn(self.norm2(x))

        return x


# ==============================================================================
# PIEBackbone: 完整骨干网络
# ==============================================================================

class PIEBackbone(nn.Module):
    """PIE 物理完整性估计骨干网络。

    Stem → PIEBlock × N → 稠密输出

    输入: [B, D, H, W] (D = C_anchor = 256)
    输出: [B, D, H, W] 保留全部维度

    Args:
        channels: 通道数 (= D = C_anchor)
        n_blocks: PIEBlock 堆叠数
        **kwargs: PIEBlock 参数
    """

    def __init__(
        self,
        channels: int = 256,
        n_blocks: int = 4,
        spectral_kernel_sizes: list = [3, 5],
        spatial_kernel_size: int = 7,
        spatial_reduction: int = 4,
        cross_n_heads: int = 4,
        cross_n_bands: int = 64,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Stem: 不改变维度，仅做初始特征混合
        self.stem = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=1, bias=False),
            nn.GroupNorm(min(32, channels), channels),
            nn.GELU(),
        )

        # PIEBlock 堆叠
        self.blocks = nn.ModuleList([
            PIEBlock(
                channels=channels,
                spectral_kernel_sizes=spectral_kernel_sizes,
                spatial_kernel_size=spatial_kernel_size,
                spatial_reduction=spatial_reduction,
                cross_n_heads=cross_n_heads,
                cross_n_bands=cross_n_bands,
                ffn_expansion=ffn_expansion,
                dropout=dropout,
            )
            for _ in range(n_blocks)
        ])

        # 最终归一化
        self.final_norm = nn.GroupNorm(min(32, channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, D, H, W]
        Returns:
            [B, D, H, W]
        """
        x = self.stem(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        return x


# ==============================================================================
# CNN3DBackbone: 消融实验基线
# ==============================================================================

class CNN3DBackbone(nn.Module):
    """简单 3D-CNN 骨干 (消融基线)。

    用于与 PIEBackbone 对比，证明因式分解设计的优越性。

    输入: [B, D, H, W] → unsqueeze → [B, 1, D, H, W]
    输出: [B, D, H, W]
    """

    def __init__(self, channels: int = 256, n_layers: int = 4) -> None:
        super().__init__()

        feat = 32
        layers = []

        # Stem
        layers.append(nn.Conv3d(1, feat, kernel_size=3, padding=1, bias=False))
        layers.append(nn.InstanceNorm3d(feat))
        layers.append(nn.GELU())

        for _ in range(n_layers - 1):
            layers.append(nn.Conv3d(feat, feat, kernel_size=3, padding=1, bias=False))
            layers.append(nn.InstanceNorm3d(feat))
            layers.append(nn.GELU())

        # 回到单通道
        layers.append(nn.Conv3d(feat, 1, kernel_size=1, bias=False))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, D, H, W] → [B, 1, D, H, W]
        x_3d = x.unsqueeze(1)
        out = self.net(x_3d)
        # [B, 1, D, H, W] → [B, D, H, W]
        return out.squeeze(1)


# ==============================================================================
# 工厂函数
# ==============================================================================

def build_backbone(config: dict) -> nn.Module:
    """根据配置创建骨干网络。"""
    backbone_cfg = config.get("backbone", {})
    btype = backbone_cfg.get("type", "pie")

    if btype == "pie":
        return PIEBackbone(
            channels=config.get("c_anchor", 256),
            n_blocks=backbone_cfg.get("n_blocks", 4),
            spectral_kernel_sizes=backbone_cfg.get("spectral_kernel_sizes", [3, 5]),
            spatial_kernel_size=backbone_cfg.get("spatial_kernel_size", 7),
            spatial_reduction=backbone_cfg.get("spatial_reduction", 4),
            cross_n_heads=backbone_cfg.get("cross_n_heads", 4),
            cross_n_bands=backbone_cfg.get("cross_n_bands", 64),
            ffn_expansion=backbone_cfg.get("ffn_expansion", 4),
            dropout=backbone_cfg.get("dropout", 0.1),
        )
    elif btype == "cnn3d":
        return CNN3DBackbone(
            channels=config.get("c_anchor", 256),
            n_layers=backbone_cfg.get("n_blocks", 4),
        )
    else:
        raise ValueError(f"未知骨干类型: {btype}")
