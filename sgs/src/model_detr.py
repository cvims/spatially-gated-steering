"""
InstanceQueryModel: DETR-style instance detector for Flux attention features.

Key differences from CenterNet (model.py):
  - N learnable instance queries replace heatmap + NMS
  - Queries cross-attend to pixel features via a Transformer decoder
  - Per-query heads: confidence (BCE), center (L1), mask (Dice+BCE)
  - K at inference = (confidence > conf_threshold).sum() — no NMS, no score tuning

Input : [B, C, 32, 32]  (C depends on feature_type)
Outputs:
  conf    : [B, N]         sigmoid confidence  (1 = real instance)
  centers : [B, N, 2]      (row, col) in [0, 32] coordinates
  masks   : [B, N, 32, 32] sigmoid instance masks

Mask prediction uses a dot-product between a per-query mask embedding and the
pixel embedding sequence — the same lightweight approach as MaskFormer.

Timestep conditioning (optional)
---------------------------------
Same sinusoidal embedding as model.py. Pass use_t_cond=True for unified mode.
"""

import torch
import torch.nn as nn

from src.model import ConvBnReLU, TimestepEmbedding, T_EMBED_DIM

EMBED_DIM = 128


class TransformerDecoderLayer(nn.Module):
    """Single decoder layer: self-attn on queries, cross-attn to pixels, FFN."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        ffn_dim = embed_dim * 4
        self.self_attn  = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
        )

    def forward(
        self,
        queries: torch.Tensor,   # [B, N, D]
        pixels:  torch.Tensor,   # [B, HW, D]
    ) -> torch.Tensor:
        q, _ = self.self_attn(queries, queries, queries)
        queries = self.norm1(queries + q)
        q, _ = self.cross_attn(queries, pixels, pixels)
        queries = self.norm2(queries + q)
        queries = self.norm3(queries + self.ffn(queries))
        return queries


class InstanceQueryModel(nn.Module):
    """
    DETR-style instance detector.

    Args:
        in_channels       : input feature channels (use dataset.in_channels)
        num_queries       : max instances the model can detect (= K_MAX at inference)
        embed_dim         : transformer embedding dimension
        num_heads         : attention heads in each decoder layer
        num_decoder_layers: depth of the transformer decoder
        base_channels     : backbone width (doubled in 2nd layer), default 32
        use_t_cond        : sinusoidal timestep conditioning (unified mode)
    """

    def __init__(
        self,
        in_channels:        int,
        num_queries:        int  = 8,
        embed_dim:          int  = EMBED_DIM,
        num_heads:          int  = 4,
        num_decoder_layers: int  = 2,
        base_channels:      int  = 32,
        use_t_cond:         bool = False,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.embed_dim   = embed_dim

        self.t_embed = TimestepEmbedding(T_EMBED_DIM) if use_t_cond else None
        effective_in = in_channels + (T_EMBED_DIM if use_t_cond else 0)

        mid  = base_channels
        wide = base_channels * 2

        # ── Shared backbone (same as CenterNet) ──────────────────────────────
        self.backbone = nn.Sequential(
            ConvBnReLU(effective_in, mid,  kernel_size=3),
            ConvBnReLU(mid,          wide, kernel_size=3),
            ConvBnReLU(wide,         wide, kernel_size=3),
        )

        # ── Project backbone features → pixel embedding sequence ─────────────
        self.pixel_proj = nn.Conv2d(wide, embed_dim, kernel_size=1)

        # ── Learnable instance queries ────────────────────────────────────────
        self.query_embed = nn.Embedding(num_queries, embed_dim)

        # ── Transformer decoder ───────────────────────────────────────────────
        self.decoder = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads)
            for _ in range(num_decoder_layers)
        ])

        # ── Per-query prediction heads ────────────────────────────────────────
        self.conf_head   = nn.Linear(embed_dim, 1)          # → sigmoid confidence
        self.center_head = nn.Linear(embed_dim, 2)          # → (row, col) in [0, 32]
        self.mask_head   = nn.Linear(embed_dim, embed_dim)  # → mask embedding

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.query_embed.weight, std=0.02)
        # Bias conf_head toward "no instance" at init so training is stable
        nn.init.constant_(self.conf_head.bias, -2.0)

    def forward(
        self,
        x:     torch.Tensor,
        t_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x     : [B, C, 32, 32]
            t_val : [B] Flux timestep values in [0, 1] — required if use_t_cond=True

        Returns:
            conf    : [B, N]         sigmoid confidence per query
            centers : [B, N, 2]      (row, col) in [0, 32]
            masks   : [B, N, 32, 32] sigmoid instance masks
        """
        B, _, H, W = x.shape

        if self.t_embed is not None and t_val is not None:
            emb = self.t_embed(t_val)[:, :, None, None].expand(-1, -1, H, W)
            x = torch.cat([x, emb], dim=1)

        feat   = self.backbone(x)                                  # [B, wide, H, W]
        pixels = self.pixel_proj(feat).flatten(2).transpose(1, 2)  # [B, HW, D]

        # Expand learnable queries to batch
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1).contiguous()  # [B, N, D]

        for layer in self.decoder:
            queries = layer(queries, pixels)                        # [B, N, D]

        conf    = self.conf_head(queries).squeeze(-1).sigmoid()    # [B, N]
        centers = self.center_head(queries).sigmoid() * 32.0       # [B, N, 2]

        # Mask: dot(query_mask_emb, pixel_emb) → per-query spatial mask
        mask_emb = self.mask_head(queries)                          # [B, N, D]
        masks = torch.bmm(mask_emb, pixels.transpose(1, 2))        # [B, N, HW]
        masks = masks.view(B, self.num_queries, H, W).sigmoid()     # [B, N, H, W]

        return conf, centers, masks
