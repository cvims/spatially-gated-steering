"""
InstanceSegmenter: lightweight dual-head CNN for center-based instance segmentation.

Input : [B, C, 32, 32]  (C depends on feature_type; use dataset.in_channels)
Outputs:
  center_heatmap : [B, 1, 32, 32]  sigmoid-activated, predicts instance center peaks
  offset_map     : [B, 2, 32, 32]  raw (dy, dx) vectors to nearest center

Architecture
------------
Shared backbone  : 3× ConvBnReLU (same-padding, 32x32 preserved throughout)
Center head      : 1x1 Conv -> Sigmoid
Offset head      : 1x1 Conv (unbounded)

Unified timestep conditioning (optional)
-----------------------------------------
Pass num_timesteps=21 to enable a learned timestep embedding (dim=T_EMBED_DIM)
that is concatenated spatially to the input before the backbone.  This lets one
model handle all denoising steps, conditioned on which step is being processed.
When num_timesteps=None (default) the model behaves exactly as before.
"""

import math

import torch
import torch.nn as nn

T_EMBED_DIM = 16  # sinusoidal embedding output dim (must be even)


class TimestepEmbedding(nn.Module):
    """
    Sinusoidal embedding of a float timestep value in [0, 1], followed by a
    learnable projection.  This is the same approach Flux uses for its own
    timestep conditioning — it generalises across different denoising schedules.

    Args:
        embed_dim : output embedding dimension (default T_EMBED_DIM)
    """

    def __init__(self, embed_dim: int = T_EMBED_DIM):
        super().__init__()
        assert embed_dim % 2 == 0, "embed_dim must be even for sinusoidal encoding"
        self.embed_dim = embed_dim
        self.proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.SiLU())

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t : [B] float tensor of actual Flux timestep values in [0, 1]
        Returns:
            [B, embed_dim]
        """
        half  = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000) *
            torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None] * freqs[None]                       # [B, half]
        emb  = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, embed_dim]
        return self.proj(emb)


class ConvBnReLU(nn.Sequential):
    """Conv2d + BatchNorm2d + ReLU with same-padding (stride=1)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class InstanceSegmenter(nn.Module):
    """
    Lightweight dual/tri-head segmenter that preserves the 32x32 spatial resolution
    through the entire network.

    Args:
        in_channels    : Number of input feature channels (use dataset.in_channels).
        base_channels  : Width of the backbone (doubled in the 2nd layer). Default 32.
        use_t_cond     : If True, prepend a sinusoidal timestep embedding to the input
                         (unified multi-timestep model).  Default False.
        use_count_head : If True, add a count regression head (global-avg-pool → linear
                         → Softplus) that predicts the number of instances as a soft
                         scalar.  Enables explicit count supervision during training.
    """

    def __init__(
        self,
        in_channels:    int,
        base_channels:  int  = 32,
        use_t_cond:     bool = False,
        use_count_head: bool = False,
    ):
        super().__init__()

        self.t_embed = TimestepEmbedding(T_EMBED_DIM) if use_t_cond else None
        effective_in = in_channels + (T_EMBED_DIM if use_t_cond else 0)

        mid  = base_channels
        wide = base_channels * 2

        # ------- Shared backbone -------
        self.backbone = nn.Sequential(
            ConvBnReLU(effective_in, mid,  kernel_size=3),
            ConvBnReLU(mid,          wide, kernel_size=3),
            ConvBnReLU(wide,         wide, kernel_size=3),
        )

        # ------- Center head -------
        self.center_head = nn.Sequential(
            nn.Conv2d(wide, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # ------- Offset head -------
        self.offset_head = nn.Conv2d(wide, 2, kernel_size=1)

        # ------- Count head (optional) -------
        # Global-average-pool the backbone → linear → Softplus.
        # Softplus gives a smooth, non-negative output with better gradients near 0
        # than ReLU, important for small K values.
        self.count_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(wide, 1),
            nn.Softplus(),
        ) if use_count_head else None

        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.constant_(self.center_head[0].bias, -2.0)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x:     torch.Tensor,
        t_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x     : [B, C, 32, 32]
            t_val : [B] float tensor of actual Flux timestep values in [0, 1].
                    Required when use_t_cond=True; ignored otherwise.
        Returns:
            center : [B, 1, 32, 32]  in (0, 1)
            offset : [B, 2, 32, 32]  unbounded (channel 0 = dy, channel 1 = dx)
            count  : [B, 1]          predicted instance count, or None if no count head
        """
        if self.t_embed is not None and t_val is not None:
            emb = self.t_embed(t_val)                                  # [B, T_EMBED_DIM]
            emb = emb[:, :, None, None].expand(-1, -1, x.shape[-2], x.shape[-1])
            x   = torch.cat([x, emb], dim=1)                          # [B, C+T_EMBED_DIM, H, W]

        feat   = self.backbone(x)
        center = self.center_head(feat)
        offset = self.offset_head(feat)
        count  = self.count_head(feat) if self.count_head is not None else None
        return center, offset, count
