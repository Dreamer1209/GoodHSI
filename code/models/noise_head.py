"""
noise_head.py — 噪声类型预测头 (v2: 查询注意力)
===================================================
用可学习查询 token + 交叉注意力从空间特征中感知退化类型。

设计原理:
    GAP (旧方案): 平均池化丢弃空间信息 → 看不到条纹噪声等局部退化
    Query Attention (新方案): 每种噪声类型对应一个可学习查询 token,
        通过交叉注意力从空间特征中"主动搜索"退化模式。
        - 条纹查询: 学会关注竖直/水平方向的周期性模式
        - 高斯噪声查询: 学会关注全局方差分布
        - 模糊查询: 学会关注高频缺失区域

    类似 DETR (Carion et al., ECCV 2020) 的 object query 思路。

复杂度: O(n_ops × H × W) — n_ops=11, 远小于空间注意力 O(H²W²)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseTypeHead(nn.Module):
    """噪声类型预测头 — 查询注意力版。

    每种退化类型对应一个可学习查询 token, 通过交叉注意力
    从骨干空间特征中提取退化线索, 再由分类器输出 logits。

    Args:
        channels: 输入特征维度 (backbone 输出通道数)
        n_ops: 退化算子数量 (默认 11)
        hidden_dim: 查询/交叉注意力的隐层维度
        n_heads: 交叉注意力头数
        n_cross_layers: 交叉注意力层数 (堆叠提升感知能力)
    """

    def __init__(
        self,
        channels: int = 256,
        n_ops: int = 11,
        hidden_dim: int = 128,
        n_heads: int = 4,
        n_cross_layers: int = 2,
    ) -> None:
        super().__init__()

        self.n_ops = n_ops
        self.hidden_dim = hidden_dim

        # 可学习噪声查询: 每种退化类型一个 token
        self.noise_queries = nn.Parameter(torch.randn(n_ops, hidden_dim) * 0.02)

        # 特征投影: backbone 通道 → hidden_dim
        self.feat_proj = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, 1, bias=False),
            nn.GroupNorm(1, hidden_dim),
        )

        # 空间位置编码（可学习, 自适应大小）
        self.pos_embed = nn.Parameter(torch.randn(1, hidden_dim, 8, 8) * 0.02)

        # 多层交叉注意力
        self.cross_layers = nn.ModuleList([
            CrossAttentionLayer(hidden_dim, n_heads)
            for _ in range(n_cross_layers)
        ])

        # 分类器: 每个查询独立预测
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: [B, D, H, W] — 骨干共享特征

        Returns:
            logits: [B, n_ops] — 退化类型 logits (未过 sigmoid)
        """
        B, C, H, W = feat.shape

        # 1. 投影特征: [B, C, H, W] → [B, hidden, H, W]
        feat_proj = self.feat_proj(feat)

        # 2. 加入位置编码 (自适应插值到当前分辨率)
        pos = F.interpolate(self.pos_embed, size=(H, W), mode='bilinear', align_corners=False)
        feat_proj = feat_proj + pos

        # 3. 展平空间: [B, hidden, H, W] → [B, H*W, hidden]
        kv = feat_proj.flatten(2).permute(0, 2, 1)

        # 4. 扩展查询: [n_ops, hidden] → [B, n_ops, hidden]
        queries = self.noise_queries.unsqueeze(0).expand(B, -1, -1)

        # 5. 多层交叉注意力: 查询迭代地从空间特征中提取信息
        for layer in self.cross_layers:
            queries = layer(queries, kv)

        # 6. 分类: [B, n_ops, hidden] → [B, n_ops, 1] → [B, n_ops]
        logits = self.classifier(queries).squeeze(-1)

        return logits


class CrossAttentionLayer(nn.Module):
    """交叉注意力层: 查询 attend to 空间特征。

    Pre-norm + cross-attention + FFN 结构。
    """

    def __init__(self, dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            dim, n_heads, batch_first=True, dropout=0.1
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
            nn.Dropout(0.1),
        )

    def forward(self, queries: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """
        Args:
            queries: [B, n_ops, dim]
            kv: [B, H*W, dim]

        Returns:
            queries: [B, n_ops, dim] (updated)
        """
        # Cross-attention + residual
        q_norm = self.norm_q(queries)
        kv_norm = self.norm_kv(kv)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        queries = queries + attn_out

        # FFN + residual
        queries = queries + self.ffn(self.norm_ffn(queries))

        return queries
