"""Pooling, heatmap and layer-binning helpers for the SD3.5-Large feature capture."""

import einops
import torch

CONCEPTS = ["persons", "background"]

# The segmentor works on a 32x32 grid, so SD3.5 features (64x64 tokens at
# 1024px) are average-pooled to this size at capture time.
TARGET_GRID = 32


def pool_tokens(x: torch.Tensor, target: int = TARGET_GRID) -> torch.Tensor:
    """
    Average-pool a [..., N, D] token sequence (N = grid_n * grid_n image
    patches, row-major h,w order) down to [..., target*target, D] via
    non-overlapping (grid_n/target) x (grid_n/target) spatial blocks.
    No-op if already at `target`.
    """
    N = x.shape[-2]
    grid_n = int(round(N ** 0.5))
    assert grid_n * grid_n == N, f"N={N} is not a perfect square"
    if grid_n == target:
        return x
    assert grid_n % target == 0, f"native grid {grid_n} must be a multiple of target grid {target}"
    factor = grid_n // target
    return einops.reduce(
        x, "... (h ph w pw) d -> ... (h w) d", "mean",
        h=target, ph=factor, w=target, pw=factor,
    )


def pool_self_attn(attn: torch.Tensor, target: int = TARGET_GRID) -> torch.Tensor:
    """
    Average-pool a square image self-attention matrix [..., N, N] down to
    [..., target*target, target*target], pooling (grid_n/target) x
    (grid_n/target) blocks on BOTH axes independently. No-op if already at
    `target`.
    """
    N = attn.shape[-1]
    assert attn.shape[-2] == N, f"expected a square attention matrix, got {attn.shape}"
    grid_n = int(round(N ** 0.5))
    assert grid_n * grid_n == N, f"N={N} is not a perfect square"
    if grid_n == target:
        return attn
    assert grid_n % target == 0, f"native grid {grid_n} must be a multiple of target grid {target}"
    factor = grid_n // target
    return einops.reduce(
        attn, "... (qh qp qw qq) (kh kp kw kq) -> ... (qh qw) (kh kw)", "mean",
        qh=target, qp=factor, qw=target, qq=factor,
        kh=target, kp=factor, kw=target, kq=factor,
    )


def normalize_heatmap(heatmap: torch.Tensor) -> torch.Tensor:
    min_vals = heatmap.amin(dim=(-2, -1), keepdim=True)
    max_vals = heatmap.amax(dim=(-2, -1), keepdim=True)
    return (heatmap - min_vals) / (max_vals - min_vals + 1e-6)


def get_concept_heatmap(image_output_vectors: torch.Tensor, concept_output_vectors: torch.Tensor,
                         grid_h: int = 32, grid_w: int = 32) -> torch.Tensor:
    """
    ConceptAttention heatmap: dot product between image-patch and concept
    vectors in the DiT's output space.

    image_output_vectors   [..., P, D]  (P = grid_h * grid_w)
    concept_output_vectors [..., C, D]
    returns                [..., C, grid_h, grid_w], min-max normalised per map
    """
    heatmap = einops.einsum(
        image_output_vectors, concept_output_vectors,
        "... p d, ... c d -> ... c p",
    )
    heatmap_2d = einops.rearrange(heatmap, "... c (h w) -> ... c h w", h=grid_h, w=grid_w)
    return normalize_heatmap(heatmap_2d)


def bin_layers(per_layer: torch.Tensor, n_bins: int = 4) -> torch.Tensor:
    """[L, ...] -> [n_bins, ...]: mean over contiguous L//n_bins layer groups
    (the last bin takes the remainder)."""
    L = per_layer.shape[0]
    bin_size = L // n_bins
    bounds = [i * bin_size for i in range(n_bins)] + [L]
    return torch.stack([per_layer[bounds[i]:bounds[i + 1]].mean(dim=0) for i in range(n_bins)])
