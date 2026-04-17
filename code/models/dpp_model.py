"""
dpp_model.py — DPP v2 + DualSpectralAdapter 完整模型
=====================================================

架构 (v2: DualSpectralAdapter):
    DualSpectralAdapter (Φ) → { image_feat → SS-UNet Backbone → Decoder
                                { noise_feat → NoiseSpatialEncoder → z_n → Classifier
                                                                      ↓
                                                              z_n 注入 backbone (FiLM/AdaLN)

训练模式:
    noise_pattern = degraded - clean                    (精确噪声)
    image_feat, noise_feat = Φ(degraded, noise_pattern, wav)  (双头光谱适配)
    z_n = E_φ(noise_feat)                                (噪声嵌入)
    noise_logits = C_ψ(z_n)                              (退化分类)
    CFG dropout: 以概率 p 将 z_n 置零                    (classifier-free guidance)
    backbone conditioned on t_emb + z_n                  (z_n 不 detach)

推理模式 (两阶段):
    Stage 1: unconditional (z_n=0) → reconstructed₁
    Stage 2: noise_est = degraded − reconstructed₁
             noise_feat = Φ.encode_noise_only(noise_est, wav)
             z_n = E_φ(noise_feat)
             conditional (z_n) → reconstructed₂
    CFG: output = reconstructed₁ + w·(reconstructed₂ − reconstructed₁)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .spectral_adapter import DualSpectralAdapter
from .spectral_decoder import SpectralDecoder
from .ssdit import SSDiTBackbone, SSUNetBackbone
from .timestep_embed import TimeEmbedding
from .noise_encoder import NoiseSpatialEncoder, DegradationClassifier


class SpatialAdaptivePromptGen(nn.Module):
    """空间自适应退化感知提示生成器。

    同时生成:
        - global_prompt [B, t_dim]: 融入 t_emb, 控制 AdaLN-Zero
        - spatial_prompt [B, C, H, W]: 调制 backbone 输入,
          在退化严重区域给更强的修复信号
    """

    def __init__(self, c_anchor: int, t_dim: int) -> None:
        super().__init__()
        self.c_anchor = c_anchor
        self.t_dim = t_dim

        # 全局分支
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c_anchor, t_dim),
            nn.GELU(),
            nn.Linear(t_dim, t_dim),
        )
        nn.init.zeros_(self.global_branch[-1].weight)
        nn.init.zeros_(self.global_branch[-1].bias)

        # 空间分支
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(c_anchor, c_anchor // 2, 3, padding=1, bias=False),
            nn.GroupNorm(1, c_anchor // 2),
            nn.GELU(),
            nn.Conv2d(c_anchor // 2, c_anchor // 4, 3, padding=1, bias=False),
            nn.GroupNorm(1, c_anchor // 4),
            nn.GELU(),
            nn.Conv2d(c_anchor // 4, c_anchor, 1),
        )
        nn.init.zeros_(self.spatial_branch[-1].weight)
        nn.init.zeros_(self.spatial_branch[-1].bias)

    def forward(self, feat: torch.Tensor):
        """
        Args:
            feat: [B, C_anchor, H, W]

        Returns:
            global_prompt: [B, t_dim]
            spatial_prompt: [B, C_anchor, H, W]
        """
        global_prompt = self.global_branch(feat)
        spatial_prompt = self.spatial_branch(feat)
        return global_prompt, spatial_prompt


class DPPModel(nn.Module):
    """DPP v2 + DualSpectralAdapter 完整模型。

    Args:
        c_anchor: 光谱适配器输出维度
        d_model: CWPE 编码维度
        n_adapter_heads: DualSpectralAdapter 头数
        wav_min: 波长范围下界 (nm)
        wav_max: 波长范围上界 (nm)
        backbone_config: 骨干配置
        n_noise_ops: 噪声类型数
        enable_decoder: 是否启用 SpectralDecoder
        p_uncond: CFG unconditional dropout 概率
    """

    def __init__(
        self,
        c_anchor: int = 64,
        d_model: int = 64,
        n_adapter_heads: int = 4,
        wav_min: float = 350.0,
        wav_max: float = 1100.0,
        backbone_config: dict = None,
        n_noise_ops: int = 11,
        enable_decoder: bool = True,
        p_uncond: float = 0.2,
    ) -> None:
        super().__init__()

        self.c_anchor = c_anchor
        self.p_uncond = p_uncond

        # 1. DualSpectralAdapter: [B, C_in, H, W] → (image_feat, noise_feat) [B, C_anchor, H, W]
        #    with wavelength locality bias for spectral detail preservation
        nrg_cfg_init = {}
        if backbone_config is not None:
            nrg_cfg_init = backbone_config
        self.adapter = DualSpectralAdapter(
            c_anchor=c_anchor,
            d_model=d_model,
            n_heads=n_adapter_heads,
            wav_min=wav_min,
            wav_max=wav_max,
            locality_alpha_init=nrg_cfg_init.get("locality_alpha_init", 0.01),
        )

        # 2. 时间步嵌入: t → [B, t_dim]
        if backbone_config is None:
            backbone_config = {}
        t_dim = backbone_config.get("t_dim", 256)
        self.time_embed = TimeEmbedding(
            d_emb=t_dim,
            channels=t_dim,
        )

        # 3. 骨干网络: [B, C_anchor, H, W] → [B, C_anchor, H, W]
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

        # 4. NRG: Noise Residual Guidance 模块
        #    noise_feat → 3D Factorized CNN + Dual Query → z_n + cls_feat
        self.noise_spatial_encoder = NoiseSpatialEncoder(
            c_in=c_anchor,
            d_noise=t_dim,
            channels=tuple(nrg_cfg_init.get("nrg_channels", [32, 64, 128, 256])),
            spec_kernel=nrg_cfg_init.get("nrg_spec_kernel", 5),
            n_heads=nrg_cfg_init.get("nrg_n_heads", 4),
            dropout=nrg_cfg_init.get("nrg_dropout", 0.1),
        )
        self.noise_classifier = DegradationClassifier(
            d_noise=t_dim,
            n_ops=n_noise_ops,
        )

        # 5. 光谱解码器 (可选)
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

        # 6. 空间自适应提示生成器
        self.prompt_gen = SpatialAdaptivePromptGen(c_anchor, t_dim)

    def encode_noise(
        self,
        noise_pattern: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> tuple:
        """NRG: 从噪声模式中提取特征。

        Args:
            noise_pattern: [B, C_in, H, W] — 噪声模式
            wavelengths: [C_in] (nm)

        Returns:
            z_n: [B, t_dim] — 噪声嵌入
            noise_logits: [B, n_ops] — 退化类型 logits
        """
        # 用 adapter 的 noise 路径做光谱压缩
        noise_feat = self.adapter.encode_noise_only(noise_pattern, wavelengths)
        z_n, cls_feat = self.noise_spatial_encoder(noise_feat)
        # 分类用 cls_feat (非零初始化), z_n (零初始化) 仅用于 backbone 注入
        noise_logits = self.noise_classifier(cls_feat)
        return z_n, noise_logits

    def encode(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """仅使用 adapter 编码图像 (不经过 backbone)。"""
        return self.adapter.encode_image_only(x, wavelengths)

    def decode(
        self,
        feat: torch.Tensor,
        skip_x: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """特征空间 → 图像空间。"""
        if not self.enable_decoder:
            raise RuntimeError("SpectralDecoder 未启用")
        return self.decoder(feat, skip_x, wavelengths)

    def _decoder_forward(self, feat, skip_x, wavelengths, encoder_features):
        """Decoder forward wrapper for gradient checkpointing."""
        return self.decoder(feat, skip_x, wavelengths, encoder_features=encoder_features)

    def forward(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        pre_encoded: Optional[torch.Tensor] = None,
        return_recon: bool = False,
        noise_cond: Optional[torch.Tensor] = None,
        noise_pattern: Optional[torch.Tensor] = None,
        apply_cfg_dropout: bool = False,
    ) -> dict:
        """完整前向传播。

        Args:
            x: [B, C_in, H, W] — 输入 HSI (x_t 或 test_image)
            wavelengths: [C_in] (nm)
            t: [B] — 时间步
            pre_encoded: [B, C_anchor, H, W] — 预计算的 adapter 特征
            return_recon: 是否返回重建结果
            noise_cond: [B, t_dim] — 预计算的噪声嵌入 z_n (推理时用)
            noise_pattern: [B, C_in, H, W] — 噪声模式 (训练时传入)
            apply_cfg_dropout: 是否应用 CFG dropout

        Returns:
            dict: noise_logits, corr_pred, quality_score, z_n, etc.
        """
        # 1. DualSpectralAdapter — 编码到锚点空间
        if pre_encoded is not None:
            adapter_feat = pre_encoded
        else:
            # 训练: 同时编码图像和噪声; 推理无噪声时只编码图像
            if noise_pattern is not None:
                adapter_feat, _ = self.adapter(x, noise_pattern, wavelengths)
            else:
                adapter_feat = self.adapter.encode_image_only(x, wavelengths)

        # 2. NRG: 噪声编码
        noise_logits = None
        z_n = noise_cond  # 推理时可以直接传入预计算的 z_n

        if noise_pattern is not None:
            # 训练模式: 从噪声模式提取特征
            z_n, noise_logits = self.encode_noise(noise_pattern, wavelengths)

        if z_n is None:
            # 无噪声条件 (unconditional mode)
            B = x.shape[0] if x is not None else adapter_feat.shape[0]
            t_dim = self.time_embed.mlp.net[-1].out_features
            z_n = torch.zeros(B, t_dim, device=adapter_feat.device)
            if noise_logits is None:
                noise_logits = torch.zeros(B, self.noise_classifier.cls_head[-1].out_features,
                                           device=adapter_feat.device)

        # CFG Dropout: 训练时以 p_uncond 概率置零
        if apply_cfg_dropout and self.training:
            B = z_n.shape[0]
            mask = torch.bernoulli(
                torch.full((B, 1), self.p_uncond, device=z_n.device)
            )
            z_n = z_n * (1 - mask)

        # 3. t 嵌入 + 噪声嵌入 + PromptIR 融合
        t_emb = None
        if t is not None:
            t_emb = self.time_embed(t)          # [B, t_dim]
            t_emb = t_emb + z_n                 # 噪声条件注入 (NOT detach)
            global_prompt, spatial_prompt = self.prompt_gen(adapter_feat)
            t_emb = t_emb + global_prompt
            adapter_feat = adapter_feat + spatial_prompt

        # 4. SS-UNet Backbone (t + noise conditioned)
        need_multi_scale = return_recon and self.enable_decoder
        if need_multi_scale and hasattr(self.backbone, 'enc_blocks'):
            # SSUNetBackbone supports return_multi_scale
            backbone_result = self.backbone(adapter_feat, t_emb,
                                             return_multi_scale=True)
        else:
            backbone_result = self.backbone(adapter_feat, t_emb)

        if isinstance(backbone_result, dict):
            backbone_out = backbone_result["output"]
            encoder_features = backbone_result.get("encoder_features", None)
        else:
            backbone_out = backbone_result
            encoder_features = None

        corr_pred = backbone_out

        # 5. 退化热力图 + 质量分数 (无监督)
        degradation_heatmap = torch.norm(corr_pred, p=2, dim=1)
        quality_score = degradation_heatmap.mean(dim=[1, 2])

        result = {
            "corr_pred": corr_pred,
            "noise_logits": noise_logits,
            "z_n": z_n,
            "degradation_heatmap": degradation_heatmap,
            "quality_score": quality_score,
        }

        # 6. 图像空间重建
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

    def inference_two_pass(
        self,
        degraded: torch.Tensor,
        wavelengths: torch.Tensor,
        guidance_scale: float = 1.5,
    ) -> dict:
        """NRG 两阶段推理 + CFG。

        Args:
            degraded: [B, C_in, H, W] — 退化图像
            wavelengths: [C_in] (nm)
            guidance_scale: CFG guidance scale (w)

        Returns:
            dict: reconstructed, noise_logits, quality_score
        """
        self.eval()
        B = degraded.shape[0]
        t_zero = torch.zeros(B, device=degraded.device)

        # Stage 1: Unconditional restoration (只用 image 路径)
        adapter_feat = self.adapter.encode_image_only(degraded, wavelengths)
        out_uncond = self.forward(
            x=degraded, wavelengths=wavelengths, t=t_zero,
            pre_encoded=adapter_feat, return_recon=True,
            noise_cond=None,
        )
        recon_uncond = out_uncond["reconstructed"]

        # Stage 2: Noise estimation + conditional restoration
        noise_est = degraded - recon_uncond
        z_n, noise_logits = self.encode_noise(noise_est, wavelengths)

        out_cond = self.forward(
            x=degraded, wavelengths=wavelengths, t=t_zero,
            pre_encoded=adapter_feat, return_recon=True,
            noise_cond=z_n,
        )
        recon_cond = out_cond["reconstructed"]

        # CFG combination
        recon_final = recon_uncond + guidance_scale * (recon_cond - recon_uncond)

        return {
            "reconstructed": recon_final,
            "reconstructed_uncond": recon_uncond,
            "reconstructed_cond": recon_cond,
            "noise_logits": noise_logits,
            "quality_score": out_uncond["quality_score"],
            "degradation_heatmap": out_uncond["degradation_heatmap"],
        }

    @classmethod
    def from_config(cls, config: dict) -> "DPPModel":
        """从配置字典创建模型。"""
        model_cfg = config.get("model", config)
        backbone_cfg = model_cfg.get("backbone", {})
        nrg_cfg = model_cfg.get("nrg", model_cfg.get("noise_encoder", {}))
        return cls(
            c_anchor=model_cfg.get("c_anchor", 64),
            d_model=model_cfg.get("d_model", 64),
            n_adapter_heads=model_cfg.get("n_heads", 4),
            wav_min=model_cfg.get("wav_min", 350.0),
            wav_max=model_cfg.get("wav_max", 1100.0),
            backbone_config=backbone_cfg,
            n_noise_ops=nrg_cfg.get("n_ops", 11),
            enable_decoder=model_cfg.get("enable_decoder", True),
            p_uncond=nrg_cfg.get("p_uncond", 0.2),
        )
