"""
ssdit.py — SS-DiT (Spectral-Spatial Degradation Transformer)
=============================================================
针对 HSI 退化评估设计的因式分解注意力 Transformer 骨干。

核心创新:
    将标准 DiT 的全空间 self-attention 因式分解为:
    ① Window Spatial Attention — 检测局部空间退化 (模糊/噪声/死像元)
    ② Channel Spectral Attention — 检测光谱退化 (smile/条纹/谱串扰)

    物理动机:
    - 空间退化是空间局部的 → 窗口注意力 O(w²·N) 足够
    - 光谱退化是通道全局的 → 通道注意力 O(C²) 高效
    - 时间步条件通过 AdaLN-Zero 注入 (来自 DiT)

数据流:
    输入: [B, D, H, W] 其中 D=C_anchor=256
    经过: Stem → SSDiTBlock × N
    输出: [B, D, H, W] 保留全部空间光谱维度

引用:
    - DiT (Peebles & Xie, ICCV 2023) — AdaLN-Zero
    - Swin Transformer (Liu et al., ICCV 2021) — Window Attention
    - Restormer (Zamir et al., CVPR 2022) — Channel Attention (MDTA)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from einops import rearrange

# Mamba (可选): 如果安装了 mamba_ssm 则使用 CUDA 内核, 否则回退到窗口注意力
try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False


# ==============================================================================
# 辅助函数
# ==============================================================================

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN 调制: x * (1 + scale) + shift。

    Args:
        x: [B, ..., C] 或 [B, C, H, W]
        shift, scale: [B, C]
    """
    if x.dim() == 4:  # [B, C, H, W]
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
    else:  # [B, N, C]
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """将特征图划分为不重叠的窗口。

    Args:
        x: [B, H, W, C]
        window_size: 窗口大小

    Returns:
        windows: [B * n_windows, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """将窗口还原为特征图。

    Args:
        windows: [B * n_windows, window_size, window_size, C]
        window_size: 窗口大小
        H, W: 原始高宽

    Returns:
        x: [B, H, W, C]
    """
    n_h = H // window_size
    n_w = W // window_size
    B = windows.shape[0] // (n_h * n_w)
    x = windows.view(B, n_h, n_w, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ==============================================================================
# Window Spatial Attention
# ==============================================================================

class WindowSpatialAttention(nn.Module):
    """Spectral Correlation Attention (SCA) — HSI 专属光谱相关性引导空间注意力。

    核心创新:
        在标准窗口注意力基础上, 加入光谱相似性偏置:
            attn = QK^T / √d + spectral_bias

        spectral_bias[i,j] = 可学习投影(cosine_sim(feature_i, feature_j))

    物理动机:
        HSI 每个像素有完整光谱矢量, 同一材质的像素光谱高度相似。
        标准 Window Attention 对窗口内所有像素一视同仁,
        SCA 让同材质像素互相关注, 不同材质像素降权。
        → 材质感知的空间特征聚合 (material-aware aggregation)

    这在 RGB 中无法实现 (3 通道不够判断材质), 是 HSI 独有优势。

    复杂度: O(w² × H*W) — 与标准 Window Attention 一致

    Args:
        dim: 特征维度
        n_heads: 注意力头数
        window_size: 窗口大小
        shift: 是否使用 shifted window
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        window_size: int = 8,
        shift: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.window_size = window_size
        self.shift = shift
        self.shift_size = window_size // 2 if shift else 0
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # 相对位置偏置 (Swin 风格)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), n_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # 预计算相对位置索引
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, ws, ws]
        coords_flat = coords.view(2, -1)  # [2, ws*ws]
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # [2, N, N]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # [N, N, 2]
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", relative_position_index)

        # ★ SCA: Learned Spectral Kernel (Non-Local Means 的可学习推广)
        #
        # 理论联系:
        #   NLM:  w(i,j) = exp(-||x_i - x_j||² / h²)          ← 固定 L2 核
        #   SCA:  K_θ(i,j) = φ_θ(x_i)^T φ_θ(x_j) × τ_head   ← 可学习核
        #
        # 每个 head 学到不同的 spectral metric:
        #   head 1: 关注叶绿素吸收   head 2: 关注水分含量
        #   head 3: 关注铁氧化物     head 4: 关注噪声模式
        #
        kernel_dim = max(dim // n_heads, 16)  # 每个 head 的核空间维度
        self.spectral_kernel_proj = nn.Linear(dim, n_heads * kernel_dim, bias=False)
        nn.init.zeros_(self.spectral_kernel_proj.weight)  # 零初始化 → 渐进学习
        self.kernel_dim = kernel_dim

        # Per-head 可学习温度 (控制材质聚类的严格程度)
        # 初始为 0 → sigmoid(0)=0.5 → 温和的核, 逐渐学到合适值
        self.spectral_temperature = nn.Parameter(torch.zeros(n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W]
        """
        B, C, H, W = x.shape
        ws = self.window_size

        # 确保 H, W 是 window_size 的倍数
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, Hp, Wp = x.shape

        # [B, C, H, W] → [B, H, W, C]
        x = x.permute(0, 2, 3, 1)

        # Shifted window
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # 划分窗口: [B*nW, ws, ws, C]
        x_windows = window_partition(x, ws)
        nW = x_windows.shape[0] // B
        x_windows = x_windows.view(-1, ws * ws, C)  # [B*nW, ws*ws, C]

        # ★ SCA: Learned Spectral Kernel
        # Step 1: 投影到 per-head 核空间
        phi = self.spectral_kernel_proj(x_windows.detach())  # detach: 省显存, kernel 通过输出学习
        BnW, N = phi.shape[:2]
        phi = phi.view(BnW, N, self.n_heads, self.kernel_dim)  # [B*nW, N, heads, kd]
        phi = phi.permute(0, 2, 1, 3)  # [B*nW, heads, N, kd]
        phi = F.normalize(phi, dim=-1)  # L2 归一化 → cosine kernel

        # Step 2: Per-head 光谱相似性 (learned NLM kernel)
        spec_bias = torch.matmul(phi, phi.transpose(-2, -1))  # [B*nW, heads, N, N]

        # Step 3: Per-head 温度调制 (控制聚类锐度)
        temp = self.spectral_temperature.sigmoid()  # [heads] ∈ (0, 1)
        spec_bias = spec_bias * temp[None, :, None, None]  # scale per head

        # QKV
        qkv = self.qkv(x_windows).reshape(-1, ws * ws, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B*nW, heads, N, head_dim]
        q, k, v = qkv.unbind(0)

        # 注意力 = 空间注意力 + 位置偏置 + ★ 光谱相关性偏置
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            ws * ws, ws * ws, -1
        )
        bias = bias.permute(2, 0, 1).unsqueeze(0)  # [1, heads, N, N]

        # 合并偏置: 位置偏置 + 光谱偏置
        combined_bias = bias + spec_bias  # [B*nW, heads, N, N]

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=combined_bias,
            scale=self.scale,
        )
        out = out.transpose(1, 2).reshape(-1, ws * ws, C)
        out = self.proj(out)

        # 还原窗口
        out = out.view(-1, ws, ws, C)
        out = window_reverse(out, ws, Hp, Wp)

        # Reverse shift
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        # 去除 padding
        if pad_h > 0 or pad_w > 0:
            out = out[:, :H, :W, :]

        # [B, H, W, C] → [B, C, H, W]
        return out.permute(0, 3, 1, 2)


# ==============================================================================
# STA: Spectral Transposed Attention + Spatial Co-occurrence Kernel
# ==============================================================================

class SpectralTransposedAttention(nn.Module):
    """STA: Spectral Transposed Attention — SCA 的对偶。

    对偶设计 (Dual-Kernel Attention):
        SCA: spatial_attn  + K_spectral(φ_i, φ_j)   # 光谱帮助空间
        STA: spectral_attn + K_spatial(ψ_c, ψ_d)    # 空间帮助光谱

    物理动机:
        SCA: "光谱相似的像素 → 同材质 → 空间上互相关注"
        STA: "空间分布相似的通道 → 同材质特征 → 光谱上互相关注"

    Transposed Attention (Restormer 风格):
        标准 Attention: [B, HW, C] → attn [HW, HW]    O(H²W²)
        转置 Attention: [B, C, HW] → attn [C, C]       O(C²)

    Spatial Co-occurrence Kernel:
        对每个通道提取空间分布统计 → 投影到核空间 → cosine similarity
        → 空间分布相似的通道获得更高注意力权重

    复杂度: O(C² + C×HW) — 与空间大小线性

    Args:
        dim: 通道维度
        n_heads: 注意力头数
        pool_size: 空间统计池化大小 (default=4 → 16维空间描述子)
    """

    def __init__(self, dim: int, n_heads: int = 8, pool_size: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.temperature = nn.Parameter(torch.ones(n_heads, 1, 1))

        # QKV + depthwise spatial context (保留 Restormer 的 depthwise conv)
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

        # ★ Spatial Co-occurrence Kernel (SCA 的对偶)
        # 每个通道的空间分布 → 池化到 ps² 维 → 投影到核空间 → cosine similarity
        self.pool_size = pool_size
        pool_dim = pool_size * pool_size
        kernel_dim = max(self.head_dim // 2, 8)
        self.spatial_kernel_proj = nn.Linear(pool_dim, kernel_dim, bias=False)
        nn.init.zeros_(self.spatial_kernel_proj.weight)  # 零初始化 → 渐进学习
        self.kernel_dim = kernel_dim

        # Per-head 可学习温度 (控制空间共现的敏感度)
        self.spatial_temperature = nn.Parameter(torch.zeros(n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W]
        """
        B, C, H, W = x.shape

        # QKV + depthwise spatial context
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape: [B, C, H, W] → [B, heads, head_dim, H*W]
        q = q.reshape(B, self.n_heads, self.head_dim, H * W)
        k = k.reshape(B, self.n_heads, self.head_dim, H * W)
        v = v.reshape(B, self.n_heads, self.head_dim, H * W)

        # L2 归一化 (Restormer 风格)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # 转置注意力: [B, heads, head_dim, head_dim]
        attn = (q @ k.transpose(-2, -1)) * self.temperature

        # ★ Spatial co-occurrence kernel bias (SCA 的对偶)
        # Step 1: 空间分布统计 → 池化到紧凑表示
        x_pool = F.adaptive_avg_pool2d(x, self.pool_size)  # [B, C, ps, ps]
        x_pool = x_pool.flatten(2)  # [B, C, ps²]
        x_pool = x_pool.view(B, self.n_heads, self.head_dim, -1)  # [B, heads, hd, ps²]

        # Step 2: 投影到核空间 + cosine similarity
        psi = self.spatial_kernel_proj(x_pool.detach())  # detach: 省显存, kernel 通过输出学习
        psi = F.normalize(psi, dim=-1)

        # Step 3: 空间共现相似度 → 偏置
        spatial_bias = torch.matmul(psi, psi.transpose(-2, -1))  # [B, heads, hd, hd]
        temp = self.spatial_temperature.sigmoid()[None, :, None, None]
        spatial_bias = spatial_bias * temp

        # 合并偏置
        attn = attn + spatial_bias
        attn = attn.softmax(dim=-1)

        # 输出
        out = (attn @ v).reshape(B, C, H, W)
        return self.proj(out)


# ==============================================================================
# Gated FFN
# ==============================================================================

class GatedFFN(nn.Module):
    """门控前馈网络 (SimpleGate 机制)。

    用 element-wise 门控替代 GELU, 参数效率更高。
    来自 NAFNet (ECCV 2022).

    Args:
        dim: 输入/输出维度
        expansion: 扩展比 (实际通道数 = dim * expansion * 2, SimpleGate 后减半)
    """

    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = dim * expansion
        self.pw1 = nn.Conv2d(dim, hidden * 2, 1)  # 2x 用于 SimpleGate
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2)
        self.pw2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] → [B, C, H, W]"""
        x = self.pw1(x)
        x = self.dw(x)
        x1, x2 = x.chunk(2, dim=1)  # SimpleGate
        x = self.pw2(x1 * x2)
        return x


# ==============================================================================
# Mamba Spatial Scan (线性复杂度全局空间感受野)
# ==============================================================================

class MambaSpatialScan(nn.Module):
    """四向 Mamba 空间扫描 — O(N) 全局空间感受野。

    物理动机:
        空间退化(条纹噪声/全局模糊)需要全局空间信息,
        窗口注意力只能看 8×8 局部区域, Mamba 能看全图。

    四向扫描 (VMamba 风格):
        ① 行正向: 左上→右下 (row-major)   — 捕捉水平纹理
        ② 行反向: 右下→左上               — 补全水平方向因果性
        ③ 列正向: 左上→右下 (column-major) — 捕捉垂直条纹噪声
        ④ 列反向: 右下→左上               — 补全垂直方向因果性

    为什么需要列扫描:
        row-major 中, 相邻列像素间隔 W 步, Mamba 几乎看不到竖直模式
        column-major 中, 相邻列像素相邻, 条纹噪声变成连续信号

    融合: 4 个方向通过可学习权重加权平均, 自适应选择信息方向

    复杂度: O(4N) — 仍为关于空间分辨率线性

    Args:
        dim: 特征维度
        d_state: SSM 状态维度
        d_conv: 局部卷积核大小
        expand: 内部扩展比
    """

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()

        # 四个方向的 Mamba 实例
        self.mamba_row_fwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=1)
        self.mamba_row_bwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=1)
        self.mamba_col_fwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=1)
        self.mamba_col_bwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=1)

        # 可学习融合权重 (初始化为均匀 1/4)
        self.fusion_weight = nn.Parameter(torch.ones(4) * 0.25)

        # 输出投影 (融合后 refine, identity 初始化)
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        with torch.no_grad():
            for i in range(dim):
                self.out_proj.weight[i, i, 0, 0] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W]
        """
        B, C, H, W = x.shape

        # ① 行正向扫描: [B, C, H, W] → [B, H*W, C] (row-major)
        x_row = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        out_row_fwd = self.mamba_row_fwd(x_row)

        # ② 行反向扫描
        out_row_bwd = self.mamba_row_bwd(x_row.flip(1)).flip(1)

        # ③ 列正向扫描: [B, C, H, W] → [B, W, H, C] → [B, H*W, C] (column-major)
        x_col = x.permute(0, 3, 2, 1).reshape(B, H * W, C)
        out_col_fwd = self.mamba_col_fwd(x_col)

        # ④ 列反向扫描
        out_col_bwd = self.mamba_col_bwd(x_col.flip(1)).flip(1)

        # 可学习加权融合
        w = F.softmax(self.fusion_weight, dim=0)

        # 行方向结果: [B, H*W, C] → [B, H, W, C]
        out_row = (w[0] * out_row_fwd + w[1] * out_row_bwd).reshape(B, H, W, C)

        # 列方向结果: [B, H*W, C] → [B, W, H, C] → [B, H, W, C]
        out_col = (w[2] * out_col_fwd + w[3] * out_col_bwd).reshape(B, W, H, C).permute(0, 2, 1, 3)

        # 融合: [B, H, W, C] → [B, C, H, W]
        out = (out_row + out_col).permute(0, 3, 1, 2)

        return self.out_proj(out)


# ==============================================================================
# SS-DiT Block
# ==============================================================================

class SpatialSpectralCrossGate(nn.Module):
    """空间-光谱交叉门控。

    让空间特征和光谱特征互相调制:
        out_spatial  = spatial * sigmoid(proj_spec(spectral))
        out_spectral = spectral * sigmoid(proj_spa(spatial))

    物理直觉:
        条纹噪声同时是空间(特定列) + 光谱(特定波段)的,
        交叉门控让模型学到"这个波段的这个位置有条纹"

    参数量: 2 × dim × dim (两个 1×1 conv)
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate_spatial = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Sigmoid(),
        )
        self.gate_spectral = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Sigmoid(),
        )
        # 初始化为 0.5 的sigmoid中心 → 初始时门控 ≈ 0.5, 两边等权
        nn.init.zeros_(self.gate_spatial[0].weight)
        nn.init.zeros_(self.gate_spectral[0].weight)

    def forward(self, feat_spatial: torch.Tensor, feat_spectral: torch.Tensor):
        """
        Args:
            feat_spatial:  [B, C, H, W] — 空间注意力输出
            feat_spectral: [B, C, H, W] — 光谱注意力输出
        Returns:
            fused: [B, C, H, W]
        """
        g_spa = self.gate_spatial(feat_spectral)   # 光谱信息门控空间
        g_spec = self.gate_spectral(feat_spatial)  # 空间信息门控光谱
        return g_spa * feat_spatial + g_spec * feat_spectral


class SSDiTBlock(nn.Module):
    """SS-DiT Block: Factorized Spatial-Spectral Attention + CrossGate + AdaLN-Zero.

    数据流 (v2 with CrossGate):
        x → Norm1 → Mamba/WindowAttn → spatial_feat
          → Norm2 → ChannelAttn     → spectral_feat
          → CrossGate(spatial, spectral) → + AdaLN-Zero(t) → residual
          → Norm3 → GatedFFN → residual

    vs v1 (串行独立):
        ❌  空间和光谱独立处理, 无法联合推理条纹噪声

    vs v2 (交叉门控):
        ✅  空间特征告诉光谱"关注哪些位置"
        ✅  光谱特征告诉空间"关注哪些波段"
        ✅  条纹噪声 (空间+光谱联合) 能被更好识别

    Args:
        dim: 特征维度
        n_heads: 注意力头数
        window_size: 空间注意力窗口大小
        t_dim: 时间步嵌入维度
        ffn_expansion: FFN 扩展比
        shift: 是否使用 shifted window
        use_mamba: 是否使用 Mamba (否则用 Window Attention)
    """

    def __init__(
        self,
        dim: int = 256,
        n_heads: int = 8,
        window_size: int = 8,
        t_dim: int = 256,
        ffn_expansion: int = 2,
        shift: bool = False,
        use_mamba: bool = False,
    ) -> None:
        super().__init__()

        # AdaLN-Zero 调制网络: t_emb → 4 × dim 调制参数
        # (shift, scale for pre-crossgate norm; gate_fused, gate_ffn for post)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(t_dim, 6 * dim),
        )
        # 零初始化 — 训练初期 block 近似 identity
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        # ① 空间注意力: Mamba (全局 O(N)) 或 Window Attention (局部 O(w²N))
        self.norm1 = nn.GroupNorm(1, dim)
        if use_mamba and HAS_MAMBA:
            self.spatial_attn = MambaSpatialScan(dim=dim)
        else:
            self.spatial_attn = WindowSpatialAttention(
                dim=dim, n_heads=n_heads, window_size=window_size, shift=shift,
            )

        # ② STA: Spectral Transposed Attention (SCA 的对偶)
        self.norm2 = nn.GroupNorm(1, dim)
        self.spectral_attn = SpectralTransposedAttention(dim=dim, n_heads=n_heads)

        # ④ 门控 FFN
        self.norm3 = nn.GroupNorm(1, dim)
        self.ffn = GatedFFN(dim=dim, expansion=ffn_expansion)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
            t_emb: [B, t_dim] 时间步嵌入 (可选, 推理时可为 None)

        Returns:
            [B, C, H, W]
        """
        if t_emb is not None:
            modulation = self.adaLN_modulation(t_emb)  # [B, 6*C]
            shift_sa, scale_sa, gate_sa, shift_ca, scale_ca, gate_ca = \
                modulation.chunk(6, dim=-1)  # 每个 [B, C]
        else:
            shift_sa = scale_sa = gate_sa = None
            shift_ca = scale_ca = gate_ca = None

        # ① SCA: Spectral Kernel Attention (空间 + 光谱核偏置)
        h_sca = self.norm1(x)
        if shift_sa is not None:
            h_sca = modulate(h_sca, shift_sa, scale_sa)
        h_sca = self.spatial_attn(h_sca)

        # ② STA: Spectral Transposed Attention (光谱 + 空间核偏置)
        h_sta = self.norm2(x)
        if shift_ca is not None:
            h_sta = modulate(h_sta, shift_ca, scale_ca)
        h_sta = self.spectral_attn(h_sta)

        # 对偶融合: SCA + STA 简单相加 (两者已各含对方域信息, 无需 CrossGate)
        h = h_sca + h_sta
        if gate_sa is not None:
            h = gate_sa[:, :, None, None] * h
        x = x + h

        # ④ Gated FFN
        h_ffn = self.ffn(self.norm3(x))
        if gate_ca is not None:
            h_ffn = gate_ca[:, :, None, None] * h_ffn
        x = x + h_ffn

        return x


# ==============================================================================
# SS-DiT Backbone
# ==============================================================================

class SSDiTBackbone(nn.Module):
    """SS-DiT 骨干网络。

    Stem → SSDiTBlock × N (交替 regular/shifted window) → FinalNorm

    输入: [B, D, H, W] (D = C_anchor = 256)
    输出: [B, D, H, W] 保留全部维度

    Args:
        dim: 通道数 (= D = C_anchor)
        n_blocks: SSDiTBlock 堆叠数
        n_heads: 注意力头数
        window_size: 窗口大小
        t_dim: 时间步嵌入维度
        ffn_expansion: FFN 扩展比
    """

    def __init__(
        self,
        dim: int = 256,
        n_blocks: int = 4,
        n_heads: int = 8,
        window_size: int = 8,
        t_dim: int = 256,
        ffn_expansion: int = 2,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False  # batch=4 显存充裕, 关闭以加速

        # 轻量 Stem: depthwise conv (不用全连接 conv)
        self.stem = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GroupNorm(1, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False),  # pointwise mix
        )

        # SSDiTBlock 堆叠 (交替 regular/shifted window)
        self.blocks = nn.ModuleList([
            SSDiTBlock(
                dim=dim,
                n_heads=n_heads,
                window_size=window_size,
                t_dim=t_dim,
                ffn_expansion=ffn_expansion,
                shift=(i % 2 == 1),  # 奇数层用 shifted window
            )
            for i in range(n_blocks)
        ])

        # 最终归一化
        self.final_norm = nn.GroupNorm(1, dim)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, D, H, W]
            t_emb: [B, t_dim] 时间步嵌入

        Returns:
            [B, D, H, W]
        """
        x = x + self.stem(x)

        for block in self.blocks:
            if self.training and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, t_emb, use_reentrant=False
                )
            else:
                x = block(x, t_emb)

        x = self.final_norm(x)
        return x


# ==============================================================================
# SS-UNet Backbone (Hourglass DiT for HSI)
# ==============================================================================

class SSUNetBackbone(nn.Module):
    """SS-UNet: 沙漏形 SS-DiT 骨干网络 (HDiT-style).

    多尺度 U-Net 结构，每个分辨率层级使用 SSDiTBlock。
    Encoder 逐级下采样 → Bottleneck 全局处理 → Decoder 逐级上采样 + Skip Connection。

    示例 (encoder_blocks=[2,4], bottleneck_blocks=8, dims=[128,256,256]):

        Input [B, 128, H, W]
        │
        ╔══ Encoder ═══════════════════════════════════╗
        ║ Level 0 @ H×W:     SSDiTBlock ×2, dim=128  ║→ skip0
        ║ ↓ Downsample (stride=2)                      ║
        ║ Level 1 @ H/2×W/2: SSDiTBlock ×4, dim=256  ║→ skip1
        ║ ↓ Downsample (stride=2)                      ║
        ╠══ Bottleneck ════════════════════════════════╣
        ║ @ H/4×W/4:         SSDiTBlock ×8, dim=256  ║
        ╠══ Decoder ═══════════════════════════════════╣
        ║ ↑ Upsample + skip1                           ║
        ║ Level 1 @ H/2×W/2: SSDiTBlock ×4, dim=256  ║
        ║ ↑ Upsample + skip0                           ║
        ║ Level 0 @ H×W:     SSDiTBlock ×2, dim=128  ║
        ╚══════════════════════════════════════════════╝
        │
        Output [B, 128, H, W]

    Args:
        dim: 输入/输出通道数 (= c_anchor)
        encoder_blocks: 每个 encoder 层级的 block 数量, e.g. [2, 4]
        bottleneck_blocks: 瓶颈层 block 数量
        dims: 每个层级 + 瓶颈的通道数, len = len(encoder_blocks) + 1
              dims[0] 必须等于 dim
        n_heads: 注意力头数
        window_sizes: 每个层级 + 瓶颈的窗口大小, e.g. [8, 16, 64]
                      len = len(encoder_blocks) + 1, 最后一个是瓶颈窗口大小
                      也可传入单个 int, 所有层级共用
        t_dim: 时间步嵌入维度
        ffn_expansion: GatedFFN 扩展比
    """

    def __init__(
        self,
        dim: int = 128,
        encoder_blocks: list = None,
        bottleneck_blocks: int = 8,
        dims: list = None,
        n_heads: int = 8,
        window_sizes = 8,
        t_dim: int = 128,
        ffn_expansion: int = 2,
        use_mamba: bool = True,
    ) -> None:
        super().__init__()

        if encoder_blocks is None:
            encoder_blocks = [2, 4]
        if dims is None:
            dims = [dim] + [dim * 2] * len(encoder_blocks)

        assert len(dims) == len(encoder_blocks) + 1, (
            f"dims 长度 ({len(dims)}) 必须等于 encoder_blocks 长度 ({len(encoder_blocks)}) + 1"
        )

        n_levels = len(encoder_blocks)
        self.n_levels = n_levels
        self.gradient_checkpointing = False
        inner_dim = dims[0]

        # 输入/输出投影: c_anchor ↔ backbone 内部维度
        # 当 dim != dims[0] 时自动启用
        if dim != inner_dim:
            self.input_proj = nn.Sequential(
                nn.Conv2d(dim, inner_dim, 1, bias=False),
                nn.GroupNorm(1, inner_dim),
            )
            self.output_proj = nn.Conv2d(inner_dim, dim, 1, bias=False)
            # 注意: 不对 output_proj 做零初始化!
            # heads 和 decoder 已零初始化, 若 output_proj 也零初始化会导致
            # 三重零链: backbone_out=0 → heads(0)=0 → decoder=0 → 梯度全零
            # AdaLN-Zero gates 已足够保证训练稳定性
        else:
            self.input_proj = nn.Identity()
            self.output_proj = nn.Identity()
        self.has_proj = (dim != inner_dim)

        # 解析 window_sizes: 支持 int (全局共用) 或 list (分层级)
        if isinstance(window_sizes, int):
            ws_list = [window_sizes] * (n_levels + 1)
        else:
            ws_list = list(window_sizes)
            assert len(ws_list) == n_levels + 1, (
                f"window_sizes 长度 ({len(ws_list)}) 必须等于 encoder_blocks 长度 + 1 ({n_levels + 1})"
            )

        # Stem (在内部维度上操作, 残差连接)
        self.stem = nn.Sequential(
            nn.Conv2d(inner_dim, inner_dim, 3, padding=1, groups=inner_dim, bias=False),
            nn.GroupNorm(1, inner_dim),
            nn.GELU(),
            nn.Conv2d(inner_dim, inner_dim, 1, bias=False),
        )

        # ====== Encoder ======
        self.enc_blocks = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()

        for i in range(n_levels):
            level_dim = dims[i]
            n_blks = encoder_blocks[i]
            level_ws = ws_list[i]
            blocks = nn.ModuleList([
                SSDiTBlock(
                    dim=level_dim, n_heads=n_heads, window_size=level_ws,
                    t_dim=t_dim, ffn_expansion=ffn_expansion,
                    shift=(j % 2 == 1), use_mamba=False,  # Encoder: Window Attn only
                )
                for j in range(n_blks)
            ])
            self.enc_blocks.append(blocks)

            # 下采样: dims[i] → dims[i+1], 空间分辨率减半
            next_dim = dims[i + 1]
            self.downsample_layers.append(nn.Sequential(
                nn.Conv2d(level_dim, next_dim, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(1, next_dim),
            ))

        # ====== Bottleneck ======
        bottleneck_dim = dims[-1]
        bottleneck_ws = ws_list[-1]  # 瓶颈层窗口大小 (可设为全局)
        self.bottleneck = nn.ModuleList([
            SSDiTBlock(
                dim=bottleneck_dim, n_heads=n_heads, window_size=bottleneck_ws,
                t_dim=t_dim, ffn_expansion=ffn_expansion,
                shift=(j % 2 == 1), use_mamba=False,  # 统一使用 SCA, 不依赖 Mamba
            )
            for j in range(bottleneck_blocks)
        ])

        # ====== Decoder (镜像 Encoder, 反向) ======
        self.upsample_layers = nn.ModuleList()
        self.skip_projs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for i in range(n_levels - 1, -1, -1):
            level_dim = dims[i]
            deeper_dim = dims[i + 1]

            # 上采样: deeper_dim → level_dim, 空间分辨率翻倍
            self.upsample_layers.append(nn.Sequential(
                nn.ConvTranspose2d(deeper_dim, level_dim, kernel_size=2, stride=2),
                nn.GroupNorm(1, level_dim),
            ))

            # Skip 投影: concat [upsampled, skip] → 1×1 conv 降通道
            self.skip_projs.append(nn.Conv2d(level_dim * 2, level_dim, 1))

            # Decoder blocks (与 Encoder 对称, 使用相同层级的 window_size)
            n_blks = encoder_blocks[i]
            level_ws = ws_list[i]
            blocks = nn.ModuleList([
                SSDiTBlock(
                    dim=level_dim, n_heads=n_heads, window_size=level_ws,
                    t_dim=t_dim, ffn_expansion=ffn_expansion,
                    shift=(j % 2 == 1), use_mamba=False,  # Decoder: Window Attn only
                )
                for j in range(n_blks)
            ])
            self.dec_blocks.append(blocks)

        # 最终归一化
        self.final_norm = nn.GroupNorm(1, inner_dim)

        # 统计 (只在 rank 0 打印, 避免 DDP 重复输出)
        total_blocks = sum(encoder_blocks) * 2 + bottleneck_blocks
        proj_str = f", proj={dim}→{inner_dim}" if dim != inner_dim else ""
        rank = int(os.environ.get("LOCAL_RANK", 0))
        if rank == 0:
            spatial_type = "Mamba" if (use_mamba and HAS_MAMBA) else "WindowAttn"
            print(f"[SSUNet] {n_levels} levels, {total_blocks} total blocks, "
                  f"dims={dims}, encoder={encoder_blocks}, bottleneck={bottleneck_blocks}, "
                  f"window_sizes={ws_list}{proj_str}, spatial={spatial_type}")

    def forward(
        self,
        x: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
        return_multi_scale: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, D, H, W] (D = c_anchor, 可能 != dims[0])
            t_emb: [B, t_dim] 时间步嵌入
            return_multi_scale: 是否返回多尺度 encoder 特征 (用于 U-Net² 解码)

        Returns:
            如果 return_multi_scale=False: [B, D, H, W]
            如果 return_multi_scale=True:
                dict {
                    "output": [B, D, H, W],
                    "encoder_features": [[B, dims[0], H, W], [B, dims[1], H/2, W/2], ...]
                }
        """
        # 输入投影: c_anchor → inner_dim
        x = self.input_proj(x)

        # Stem (残差)
        x = x + self.stem(x)

        # ====== Encoder ======
        skips = []
        encoder_features = []  # U-Net² 多尺度输出
        for i in range(self.n_levels):
            for blk in self.enc_blocks[i]:
                if self.training and self.gradient_checkpointing:
                    x = torch.utils.checkpoint.checkpoint(
                        blk, x, t_emb, use_reentrant=False
                    )
                else:
                    x = blk(x, t_emb)
            skips.append(x)
            if return_multi_scale:
                encoder_features.append(x)  # 保存 encoder 每层输出
            x = self.downsample_layers[i](x)

        # ====== Bottleneck ======
        for blk in self.bottleneck:
            if self.training and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    blk, x, t_emb, use_reentrant=False
                )
            else:
                x = blk(x, t_emb)

        # ====== Decoder ======
        for i in range(self.n_levels):
            x = self.upsample_layers[i](x)
            skip_idx = self.n_levels - 1 - i  # 反向取 skip
            skip = skips[skip_idx]
            x = self.skip_projs[i](torch.cat([x, skip], dim=1))
            for blk in self.dec_blocks[i]:
                if self.training and self.gradient_checkpointing:
                    x = torch.utils.checkpoint.checkpoint(
                        blk, x, t_emb, use_reentrant=False
                    )
                else:
                    x = blk(x, t_emb)

        x = self.final_norm(x)

        # 输出投影: inner_dim → c_anchor
        x = self.output_proj(x)

        if return_multi_scale:
            return {"output": x, "encoder_features": encoder_features}
        return x
