"""
spectral_decoder.py — U-Net² 增强型光谱解码器
================================================
将 c_anchor 维特征空间解码回任意 C_in 的图像空间,
同时融合 backbone 多尺度 encoder 特征和原始输入 skip connection。

核心设计 (U-Net²):
    1. Cross-Attention: Q=CWPE(input_wav), K=CWPE(anchor_wav), V=feat
       将 c_anchor → C_in (光谱解压)
    2. 多尺度特征融合: 接收 backbone encoder 的多尺度特征
       [128, H, W] + [256, H/2, W/2] → 投影 → 上采样 → 逐波段融合
       为 decoder 补充高分辨率纹理和中尺度结构细节
    3. Skip Fusion: 逐波段融合解码结果 + 多尺度特征 + 原始输入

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
        """
        Args:
            encoder_features: list of [B, dim_i, H_i, W_i]
            target_size: (H, W) — 目标空间分辨率

        Returns:
            [B, out_channels, H, W]
        """
        out = None
        for feat, proj in zip(encoder_features, self.projectors):
            projected = proj(feat)  # [B, out_ch, H_i, W_i]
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


class SpectralDecoder(nn.Module):
    """U-Net² 增强型光谱解码器。

    Args:
        adapter: SpectralAdapter 实例 (共享其 anchor_wavelengths)
        encoder_dims: backbone encoder 各层维度, e.g. [128, 256]
        skip_hidden: skip fusion 网络的隐层通道数
        ms_channels: 多尺度特征投影后的通道数
    """

    def __init__(self, adapter, encoder_dims: list = None,
                 skip_hidden: int = 16, ms_channels: int = 32) -> None:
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
            # 将多尺度特征从空间域转换为逐波段信号
            # ms_channels → 1 per band (shared across all bands)
            self.ms_to_band = nn.Sequential(
                nn.Conv2d(ms_channels, ms_channels, 3, padding=1, groups=ms_channels),
                nn.GELU(),
                nn.Conv2d(ms_channels, 1, 1),
            )
            nn.init.normal_(self.ms_to_band[-1].weight, std=0.01)
            nn.init.zeros_(self.ms_to_band[-1].bias)

        # ========== 3. Skip Fusion ==========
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

        # ========== 4. 3D Spectral Refinement ==========
        # 沿光谱轴 kernel=3: 每个波段看左右邻居, 利用 HSI 相邻波段高相关性
        # [B, 1, C, H, W] → Conv3d → [B, 1, C, H, W]
        spec_hidden = 8
        self.spectral_refine = nn.Sequential(
            nn.Conv3d(1, spec_hidden, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.GELU(),
            nn.Conv3d(spec_hidden, 1, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
        )
        # 零初始化: 初始时该模块输出 ≈ 0, 残差学习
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
        """逐波段融合: cross-attn 输出 + skip + 多尺度特征。

        强制 fp32 防止 bf16/fp16 梯度溢出。
        """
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
        """U-Net² 解码: 特征空间 → 图像空间 + 多尺度融合 + skip。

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
            # 将多尺度空间特征广播到每个波段
            ms_band_spatial = self.ms_to_band(ms_feat)  # [B, 1, H, W]
            ms_band = ms_band_spatial.expand(B, C_in, H, W)  # [B, C_in, H, W]

        # Step 3: Skip fusion (逐波段融合)
        residual = self._fuse_skip(coarse, skip_x, ms_band)  # [B, C_in, H, W]

        # Step 4: 3D Spectral Refinement (跨波段信息交换)
        # [B, C_in, H, W] → [B, 1, C_in, H, W] → Conv3d → [B, 1, C_in, H, W]
        residual_3d = residual.unsqueeze(1)  # [B, 1, C, H, W]
        spectral_correction = self.spectral_refine(residual_3d).squeeze(1)  # [B, C, H, W]
        residual = residual + spectral_correction  # 残差: 加上跨波段修正

        return residual
