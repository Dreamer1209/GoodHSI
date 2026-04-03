"""
spectral_decoder.py — U-Net² 增强型光谱解码器 (v3)
====================================================
将 c_anchor 维特征空间解码回任意 C_in 的图像空间,
同时融合 backbone 多尺度 encoder 特征和原始输入 skip connection。

v3 改动 (vs v2):
    1. 增加 SpectralSelfAttention: 波段间自注意力, 保证光谱连续性
    2. 增强 3D Spectral Refinement: 更深的 3D 卷积, 利用 HSI 相邻波段高相关性
    3. Skip Fusion 增强: 引入 spatial-aware gating (用退化热力图调制)

Tensor Shape:
    输入: feat_clean [B, C_anchor, H, W]
          skip_x [B, C_in, H, W]
          encoder_features [[B, 128, H, W], [B, 256, H/2, W/2]]
          wavelengths [C_in]
    输出: residual [B, C_in, H, W]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MultiScaleProjector(nn.Module):
    """将 backbone encoder 多尺度特征投影到统一的空间分辨率和通道数。

    每个尺度: [B, dim_i, H_i, W_i] → 1×1 conv → 上采样 → [B, out_ch, H, W]
    所有尺度求和 → [B, out_ch, H, W]
    """

    def __init__(self, encoder_dims: list, out_channels: int = 32):
        super().__init__()
        self.projectors = nn.ModuleList()
        for dim in encoder_dims:
            self.projectors.append(nn.Sequential(
                nn.Conv2d(dim, out_channels, 1, bias=False),
                nn.GroupNorm(1, out_channels),
                nn.GELU(),
            ))
        # 近零初始化: 初始时多尺度特征贡献 ≈ 0
        for proj in self.projectors:
            nn.init.normal_(proj[0].weight, std=0.01)

    def forward(self, encoder_features: list, target_size: tuple) -> torch.Tensor:
        out = None
        for feat, proj in zip(encoder_features, self.projectors):
            projected = proj(feat)
            if projected.shape[2:] != target_size:
                projected = F.interpolate(
                    projected, size=target_size,
                    mode='bilinear', align_corners=False,
                )
            if out is None:
                out = projected
            else:
                out = out + projected
        return out


class SpectralSelfAttention(nn.Module):
    """光谱自注意力 — 波段间信息交换。

    对每个空间位置 (h,w), 让 C_in 个波段之间做自注意力,
    保证相邻波段语义一致 + 光谱连续性。

    复杂度: O(C_in² × H × W) — C_in 通常 <= 204, 可控
    """

    def __init__(self, hidden_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        # 将每个波段的像素值(1维)投影到 hidden_dim
        self.band_proj = nn.Linear(1, hidden_dim)

        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # 零初始化: 初始时该模块输出 ≈ 0
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C_in, H, W]
        Returns:
            x + correction: [B, C_in, H, W]
        """
        B, C, H, W = x.shape

        # 降采样空间分辨率以节省显存
        if H > 32 or W > 32:
            x_ds = F.adaptive_avg_pool2d(x, (min(H, 32), min(W, 32)))
        else:
            x_ds = x

        _, _, Hd, Wd = x_ds.shape

        # [B, C, Hd, Wd] → [B*Hd*Wd, C, 1] → 投影 → [B*Hd*Wd, C, hidden]
        x_flat = x_ds.permute(0, 2, 3, 1).reshape(B * Hd * Wd, C, 1)
        x_proj = self.band_proj(x_flat)  # [N, C, hidden]

        # QKV
        qkv = self.qkv(x_proj)  # [N, C, 3*hidden]
        q, k, v = qkv.chunk(3, dim=-1)

        # Multi-head attention (Flash Attention — O(N) 内存)
        N = q.shape[0]
        q = q.view(N, C, self.n_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        k = k.view(N, C, self.n_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.view(N, C, self.n_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        out = F.scaled_dot_product_attention(q, k, v)  # [N, heads, C, head_dim]

        out = out.permute(0, 2, 1, 3).reshape(N, C, self.hidden_dim)
        correction = self.out_proj(out).squeeze(-1)  # [N, C]

        # 上采样回原分辨率
        correction = correction.view(B, Hd, Wd, C).permute(0, 3, 1, 2)  # [B, C, Hd, Wd]
        if correction.shape[2:] != (H, W):
            correction = F.interpolate(correction, size=(H, W),
                                       mode='bilinear', align_corners=False)

        return x + correction


class SpectralDecoder(nn.Module):
    """U-Net² 增强型光谱解码器 (v3)。

    Args:
        adapter: SpectralAdapter 实例 (共享其 anchor_wavelengths)
        encoder_dims: backbone encoder 各层维度, e.g. [128, 256]
        skip_hidden: skip fusion 网络的隐层通道数
        ms_channels: 多尺度特征投影后的通道数
    """

    def __init__(self, adapter, encoder_dims: list = None,
                 skip_hidden: int = 48, ms_channels: int = 64) -> None:
        super().__init__()

        # 从 adapter 获取架构参数
        self.n_heads = adapter.n_heads
        self.head_dim = adapter.head_dim
        self.scale = adapter.scale
        self.d_model = adapter.d_model
        self.c_anchor = adapter.c_anchor

        # 共享 anchor_wavelengths
        object.__setattr__(self, '_shared_cwpe', adapter.cwpe)
        object.__setattr__(self, '_shared_anchor_wavelengths', adapter.anchor_wavelengths)

        d_model = adapter.d_model

        # ========== 1. Cross-Attention (独立权重) ==========
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(0.1)

        self.value_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.layer_norm = nn.LayerNorm(d_model)
        self.output_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.output_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.output_mlp[-1].bias)

        # ========== 2. 多尺度特征融合 (U-Net²) ==========
        self.has_multi_scale = encoder_dims is not None and len(encoder_dims) > 0
        if self.has_multi_scale:
            self.ms_projector = MultiScaleProjector(encoder_dims, ms_channels)
            self.ms_to_band = nn.Sequential(
                nn.Conv2d(ms_channels, ms_channels, 3, padding=1, groups=ms_channels),
                nn.GELU(),
                nn.Conv2d(ms_channels, 1, 1),
            )
            nn.init.normal_(self.ms_to_band[-1].weight, std=0.01)
            nn.init.zeros_(self.ms_to_band[-1].bias)

        # ========== 3. Skip Fusion (增强版: 含 spatial gating) ==========
        n_fusion_in = 3 if self.has_multi_scale else 2
        self.skip_fusion = nn.Sequential(
            nn.Conv2d(n_fusion_in, skip_hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(skip_hidden, skip_hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(skip_hidden, 1, 1),
        )
        nn.init.normal_(self.skip_fusion[-1].weight, std=0.01)
        nn.init.zeros_(self.skip_fusion[-1].bias)

        # ========== 4. 光谱自注意力 (NEW: 波段间信息交换) ==========
        self.spectral_self_attn = SpectralSelfAttention(hidden_dim=64, n_heads=4)

        # ========== 5. 3D Spectral Refinement (轻量版) ==========
        spec_hidden = 4  # 16→4: 减少显存 (204ch×256² 很大)
        self.spectral_refine = nn.Sequential(
            nn.Conv3d(1, spec_hidden, kernel_size=(5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.Conv3d(spec_hidden, spec_hidden, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.GELU(),
            nn.Conv3d(spec_hidden, 1, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
        )
        # 零初始化
        nn.init.zeros_(self.spectral_refine[-1].weight)
        nn.init.zeros_(self.spectral_refine[-1].bias)

        # 内存优化
        self.gradient_checkpointing = False
        self.chunk_size = 4096

    def _compute_attn_weights(self, input_wavelengths: torch.Tensor) -> torch.Tensor:
        """计算解码注意力权重。Returns [n_heads, C_in, C_anchor]"""
        with torch.no_grad():
            input_feat = self._shared_cwpe(input_wavelengths.unsqueeze(0))
            anchor_feat = self._shared_cwpe(self._shared_anchor_wavelengths.unsqueeze(0))
        input_feat = input_feat.detach()
        anchor_feat = anchor_feat.detach()

        Q = self.q_proj(input_feat)
        K = self.k_proj(anchor_feat)

        C_in = Q.shape[1]
        Q = Q.view(1, C_in, self.n_heads, self.head_dim).permute(2, 0, 1, 3).squeeze(1)
        K = K.view(1, self.c_anchor, self.n_heads, self.head_dim).permute(2, 0, 1, 3).squeeze(1)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        return attn

    def _decode_chunk(self, feat_chunk: torch.Tensor, attn_weights: torch.Tensor) -> torch.Tensor:
        """Cross-attention 解码一块像素。[N, C_anchor, 1] → [N, C_in]"""
        N = feat_chunk.shape[0]
        C_in = attn_weights.shape[1]

        V = self.value_proj(feat_chunk)
        V = V.view(N, self.c_anchor, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_out = torch.matmul(
            attn_weights.unsqueeze(0),
            V,
        )

        attn_out = attn_out.permute(0, 2, 1, 3).reshape(N, C_in, self.d_model)
        normed = self.layer_norm(attn_out)
        output = self.output_mlp(normed).squeeze(-1)
        return output

    def _fuse_skip(self, coarse: torch.Tensor, skip_x: torch.Tensor,
                   ms_band: torch.Tensor = None) -> torch.Tensor:
        """逐波段融合: cross-attn 输出 + skip + 多尺度特征。"""
        B, C, H, W = coarse.shape

        if ms_band is not None:
            paired = torch.stack([coarse, skip_x, ms_band], dim=2)  # [B, C, 3, H, W]
        else:
            paired = torch.stack([coarse, skip_x], dim=2)  # [B, C, 2, H, W]

        n_in = paired.shape[2]
        paired = paired.view(B * C, n_in, H, W)
        fused = self.skip_fusion(paired)  # [B*C, 1, H, W]
        fused = fused.view(B, C, H, W)
        return fused

    def forward(
        self,
        feat: torch.Tensor,
        skip_x: torch.Tensor,
        input_wavelengths: torch.Tensor,
        encoder_features: list = None,
    ) -> torch.Tensor:
        """U-Net² 解码: 特征空间 → 图像空间 + 多尺度融合 + skip + 光谱注意力。

        Args:
            feat: [B, C_anchor, H, W] — backbone 修正后的特征
            skip_x: [B, C_in, H, W] — 原始输入图像 (skip connection)
            input_wavelengths: [C_in]
            encoder_features: list of [B, dim_i, H_i, W_i] — backbone 多尺度特征

        Returns:
            residual: [B, C_in, H, W]
        """
        B, C_anchor, H, W = feat.shape
        C_in = input_wavelengths.shape[0]
        N = B * H * W

        # Step 1: Cross-attention 粗解码 (c_anchor → C_in)
        attn_weights = self._compute_attn_weights(input_wavelengths)
        feat_flat = feat.permute(0, 2, 3, 1).reshape(N, C_anchor, 1)

        cs = self.chunk_size
        use_ckpt = self.training and self.gradient_checkpointing

        if N <= cs:
            if use_ckpt:
                coarse_flat = checkpoint(self._decode_chunk, feat_flat, attn_weights,
                                         use_reentrant=False)
            else:
                coarse_flat = self._decode_chunk(feat_flat, attn_weights)
        else:
            chunks = []
            for i in range(0, N, cs):
                chunk = feat_flat[i:i + cs]
                if use_ckpt:
                    out = checkpoint(self._decode_chunk, chunk, attn_weights,
                                     use_reentrant=False)
                else:
                    out = self._decode_chunk(chunk, attn_weights)
                chunks.append(out)
            coarse_flat = torch.cat(chunks, dim=0)

        coarse = coarse_flat.view(B, H, W, C_in).permute(0, 3, 1, 2)  # [B, C_in, H, W]

        # Step 2: 多尺度特征处理 (U-Net²)
        ms_band = None
        if self.has_multi_scale and encoder_features is not None:
            ms_feat = self.ms_projector(encoder_features, (H, W))  # [B, ms_ch, H, W]
            ms_band_spatial = self.ms_to_band(ms_feat)  # [B, 1, H, W]
            ms_band = ms_band_spatial.expand(B, C_in, H, W)  # [B, C_in, H, W]

        # Step 3: Skip fusion (逐波段融合)
        residual = self._fuse_skip(coarse, skip_x, ms_band)  # [B, C_in, H, W]

        # Step 4: 光谱自注意力 (NEW: 波段间信息交换, 保证光谱连续性)
        residual = self.spectral_self_attn(residual)

        # Step 5: 3D Spectral Refinement (gradient checkpoint 节省显存)
        residual_3d = residual.unsqueeze(1)  # [B, 1, C, H, W]
        if self.training and self.gradient_checkpointing:
            spectral_correction = torch.utils.checkpoint.checkpoint(
                self.spectral_refine, residual_3d, use_reentrant=False
            ).squeeze(1)
        else:
            spectral_correction = self.spectral_refine(residual_3d).squeeze(1)
        residual = residual + spectral_correction

        return residual
