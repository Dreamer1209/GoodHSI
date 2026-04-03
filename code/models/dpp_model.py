"""
dpp_model.py — DPP v2 完整模型组装
====================================
Dense Physical Prompting v2 完整流水线:
    SpectralAdapter (t-agnostic) → SS-DiT Backbone (t-conditioned) → NoiseHead

训练模式:
    x_t = interpolate(clean, degraded, t)
    output = model(x_t, wavelengths, t, return_recon=True)
    loss = L_recon + α·L_noise

    - L_recon: Charbonnier(reconstructed, clean)  — 图像空间重建 (主 Loss)
    - L_noise: BCE(noise_logits, labels)           — 噪声类型分类 (辅助, 带 warmup)

推理模式:
    t = 0, x_t = test_image
    quality_score = ||corr_pred||
    noise_types = sigmoid(noise_logits)
    clean_pred = decode(adapter_feat + corr_pred)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .spectral_adapter import SpectralAdapter
from .spectral_decoder import SpectralDecoder
from .ssdit import SSDiTBackbone, SSUNetBackbone
from .timestep_embed import TimeEmbedding
from .noise_head import NoiseTypeHead


class SpatialAdaptivePromptGen(nn.Module):
    """空间自适应退化感知提示生成器。

    v1 (旧): GAP → MLP → [B, t_dim] (全局, 丢失空间信息)
    v2 (新): 同时生成:
        - global_prompt [B, t_dim]: 融入 t_emb, 控制 AdaLN-Zero
        - spatial_prompt [B, C, H, W]: 调制 backbone 输入,
          在退化严重区域给更强的修复信号

    物理直觉:
        退化是空间不均匀的 (如条纹只在某些列, 死像素在某些位置)
        空间提示图让 backbone 知道"哪里需要重点修复"
    """

    def __init__(self, c_anchor: int, t_dim: int) -> None:
        super().__init__()
        self.c_anchor = c_anchor
        self.t_dim = t_dim

        # 全局分支: 生成 t_emb 融合用的全局提示
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c_anchor, t_dim),
            nn.GELU(),
            nn.Linear(t_dim, t_dim),
        )
        # 零初始化
        nn.init.zeros_(self.global_branch[-1].weight)
        nn.init.zeros_(self.global_branch[-1].bias)

        # 空间分支: 生成空间自适应调制图
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(c_anchor, c_anchor // 2, 3, padding=1, bias=False),
            nn.GroupNorm(1, c_anchor // 2),
            nn.GELU(),
            nn.Conv2d(c_anchor // 2, c_anchor // 4, 3, padding=1, bias=False),
            nn.GroupNorm(1, c_anchor // 4),
            nn.GELU(),
            nn.Conv2d(c_anchor // 4, c_anchor, 1),
        )
        # 零初始化: 初始时空间调制 ≈ 0 (残差学习)
        nn.init.zeros_(self.spatial_branch[-1].weight)
        nn.init.zeros_(self.spatial_branch[-1].bias)

    def forward(self, feat: torch.Tensor):
        """
        Args:
            feat: [B, C_anchor, H, W] — adapter 特征

        Returns:
            global_prompt: [B, t_dim] — 融入 t_emb
            spatial_prompt: [B, C_anchor, H, W] — 调制 backbone 输入
        """
        global_prompt = self.global_branch(feat)      # [B, t_dim]
        spatial_prompt = self.spatial_branch(feat)     # [B, C, H, W]
        return global_prompt, spatial_prompt

class DPPModel(nn.Module):
    """DPP v2 完整模型。

    Args:
        c_anchor: 光谱适配器输出维度 / 骨干通道数
        d_model: CWPE 编码维度
        n_adapter_heads: SpectralAdapter CrossAttention 头数
        wav_min: 波长范围下界 (nm)
        wav_max: 波长范围上界 (nm)
        backbone_config: 骨干配置 (支持 ssdit / ssunet)
        n_noise_ops: 噪声类型数
        head_hidden_dim: NoiseHead 隐层维度
        enable_decoder: 是否启用 SpectralDecoder
    """

    def __init__(
        self,
        c_anchor: int = 256,
        d_model: int = 64,
        n_adapter_heads: int = 4,
        wav_min: float = 350.0,
        wav_max: float = 1100.0,
        backbone_config: dict = None,
        head_hidden_dim: int = 128,
        n_noise_ops: int = 11,
        enable_decoder: bool = True,
    ) -> None:
        super().__init__()

        self.c_anchor = c_anchor

        # 1. 光谱适配器: [B, C_in, H, W] → [B, C_anchor, H, W]
        #    t-agnostic: 只看波长, 不看退化程度
        self.adapter = SpectralAdapter(
            c_anchor=c_anchor,
            d_model=d_model,
            n_heads=n_adapter_heads,
            wav_min=wav_min,
            wav_max=wav_max,
        )

        # 2. 时间步嵌入: t → [B, t_dim]
        #    t_dim 独立于 c_anchor, 避免过高的投影比 (c_anchor=32 → 3072 = 96×)
        t_dim = backbone_config.get("t_dim", 256)
        self.time_embed = TimeEmbedding(
            d_emb=t_dim,
            channels=t_dim,
        )

        # 3. 骨干网络: [B, C_anchor, H, W] → [B, C_anchor, H, W]
        #    支持 ssdit (flat) 和 ssunet (hourglass) 两种类型
        if backbone_config is None:
            backbone_config = {}
        backbone_type = backbone_config.get("type", "ssdit")

        if backbone_type == "ssunet":
            self.backbone = SSUNetBackbone(
                dim=c_anchor,
                encoder_blocks=backbone_config.get("encoder_blocks", [2, 4]),
                bottleneck_blocks=backbone_config.get("bottleneck_blocks", 8),
                dims=backbone_config.get("dims", None),
                n_heads=backbone_config.get("n_heads", 8),
                window_sizes=backbone_config.get("window_sizes",
                              backbone_config.get("window_size", 8)),
                t_dim=t_dim,
                ffn_expansion=backbone_config.get("ffn_expansion", 2),
            )
        else:
            self.backbone = SSDiTBackbone(
                dim=c_anchor,
                n_blocks=backbone_config.get("n_blocks", 4),
                n_heads=backbone_config.get("n_heads", 8),
                window_size=backbone_config.get("window_size", 8),
                t_dim=t_dim,
                ffn_expansion=backbone_config.get("ffn_expansion", 2),
            )

        # 4. 噪声类型预测头: [B, D, H, W] → [B, n_ops]
        #    backbone_out 直接作为 corr_pred, 不再需要 spatial/spectral heads
        self.noise_head = NoiseTypeHead(
            channels=c_anchor,
            n_ops=n_noise_ops,
            hidden_dim=head_hidden_dim,
        )

        # 6. 光谱解码器 (可选): [B, C_anchor, H, W] → [B, C_in, H, W]
        #    U-Net²: 接收 backbone 多尺度 encoder 特征
        self.enable_decoder = enable_decoder
        if enable_decoder:
            encoder_dims = None
            if backbone_type == "ssunet":
                bb_dims = backbone_config.get("dims", [128, 256, 512])
                encoder_dims = bb_dims[:-1]
            self.decoder = SpectralDecoder(
                self.adapter,
                encoder_dims=encoder_dims,
            )

        # 7. PromptIR: 空间自适应退化感知提示生成器
        #    v2: 同时生成全局 prompt (融入 t_emb) + 空间提示图 (调制 backbone 输入)
        #    在退化严重的区域给更强的修复信号
        self.prompt_gen = SpatialAdaptivePromptGen(c_anchor, t_dim)
        

    def encode(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """仅使用 adapter 编码 (不经过 backbone)。

        用于可视化或特征空间分析。

        Args:
            x: [B, C_in, H, W]
            wavelengths: [C_in] (nm)

        Returns:
            [B, C_anchor, H, W]
        """
        return self.adapter(x, wavelengths)

    def decode(
        self,
        feat: torch.Tensor,
        skip_x: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """特征空间 → 图像空间 (通过 SpectralDecoder + skip fusion)。

        Args:
            feat: [B, C_anchor, H, W]
            skip_x: [B, C_in, H, W] — 原始输入 (skip connection)
            wavelengths: [C_in] (nm)

        Returns:
            [B, C_in, H, W]
        """
        if not self.enable_decoder:
            raise RuntimeError("SpectralDecoder 未启用, 请设置 enable_decoder=True")
        return self.decoder(feat, skip_x, wavelengths)

    def forward(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        pre_encoded: Optional[torch.Tensor] = None,
        return_recon: bool = False,
    ) -> dict:
        """完整前向传播。

        Args:
            x: [B, C_in, H, W] — 输入 HSI (x_t 或 test_image)
            wavelengths: [C_in] (nm) — 物理波长
            t: [B] — 时间步 (训练时提供, 推理时 t=0 或 None)
            pre_encoded: [B, C_anchor, H, W] — 预计算的 adapter 特征 (可选,
                推理时可传入避免重复编码)
            return_recon: 是否返回图像空间重建结果

        Returns:
            dict: g_space, g_spec, noise_logits, corr_pred, quality_score,
                  reconstructed (仅当 return_recon=True)
        """
        # 1. SpectralAdapter — 编码到锚点空间
        if pre_encoded is not None:
            adapter_feat = pre_encoded
        else:
            adapter_feat = self.adapter(x, wavelengths)  # [B, C_anchor, H, W]

        # 2. t 嵌入 + PromptIR 融合
        t_emb = None
        if t is not None:
            t_emb = self.time_embed(t)  # [B, t_dim]
            # PromptIR v2: 空间自适应退化感知提示
            global_prompt, spatial_prompt = self.prompt_gen(adapter_feat)
            t_emb = t_emb + global_prompt  # 全局提示融入时间步条件
            # 空间提示调制 backbone 输入: 退化严重区域获得更强修复信号
            adapter_feat = adapter_feat + spatial_prompt

        # 3. SS-DiT Backbone (t-conditioned)
        #    backbone_out 直接作为退化修正向量 corr_pred
        #    U-Net²: 同时返回多尺度 encoder 特征
        need_multi_scale = return_recon and self.enable_decoder
        backbone_result = self.backbone(adapter_feat, t_emb,
                                         return_multi_scale=need_multi_scale)

        if isinstance(backbone_result, dict):
            backbone_out = backbone_result["output"]
            encoder_features = backbone_result["encoder_features"]
        else:
            backbone_out = backbone_result
            encoder_features = None

        corr_pred = backbone_out

        # 4. 噪声类型预测
        noise_logits = self.noise_head(backbone_out)  # [B, n_ops]

        # 5. 退化热力图 + 质量分数 (推理时用)
        degradation_heatmap = torch.norm(corr_pred, p=2, dim=1)   # [B, H, W]
        quality_score = degradation_heatmap.mean(dim=[1, 2])       # [B]

        result = {
            "corr_pred": corr_pred,
            "noise_logits": noise_logits,
            "degradation_heatmap": degradation_heatmap,
            "quality_score": quality_score,
        }

        # 6. 图像空间重建 (U-Net² 多尺度融合 + skip connection):
        if return_recon and self.enable_decoder:
            feat_clean_pred = adapter_feat + corr_pred
            residual = self.decoder(
                feat_clean_pred, x, wavelengths,
                encoder_features=encoder_features,
            )
            if x is not None:
                result["reconstructed"] = x + residual
            else:
                result["reconstructed"] = residual

        return result

    @classmethod
    def from_config(cls, config: dict) -> "DPPModel":
        """从配置字典创建模型。"""
        model_cfg = config.get("model", config)
        backbone_cfg = model_cfg.get("backbone", {})
        noise_head_cfg = model_cfg.get("noise_head", {})
        return cls(
            c_anchor=model_cfg.get("c_anchor", 256),
            d_model=model_cfg.get("d_model", 64),
            n_adapter_heads=model_cfg.get("n_heads", 4),
            wav_min=model_cfg.get("wav_min", 350.0),
            wav_max=model_cfg.get("wav_max", 1100.0),
            backbone_config=backbone_cfg,
            head_hidden_dim=noise_head_cfg.get("hidden_dim",
                            model_cfg.get("heads", {}).get("hidden_dim", 128)),
            n_noise_ops=noise_head_cfg.get("n_ops", 11),
            enable_decoder=model_cfg.get("enable_decoder", True),
        )
