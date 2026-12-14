"""
Runtime for the SGS instance segmentor: feature binning, noise-level
conditioning and mask prediction from the DiT's attention features.
"""

import math

import einops
import torch

from src.model_detr import InstanceQueryModel


def flux_denoising_schedule(
    num_steps: int = 21,
    image_seq_len: int = 1024,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> list[float]:
    """
    Reconstructs FLUX.1-dev's shifted-cosine denoising schedule -- the same
    formula models/flux/sampling.py::get_schedule() uses -- so the
    segmentor's timestep-conditioning input matches the physical noise
    level at each step exactly as it did during training.
    """
    t = torch.linspace(1.0, 0.0, num_steps + 1)
    m = (max_shift - base_shift) / (math.log(4096) - math.log(256))
    mu = m * math.log(image_seq_len) + (base_shift - m * math.log(256))
    exp_mu = math.exp(mu)
    shifted = exp_mu / (exp_mu + (1.0 / t.clamp(min=1e-8) - 1.0))
    return shifted[:num_steps].tolist()


def _concept_heatmaps(attention_dict: dict) -> torch.Tensor:
    """
    Per-concept spatial heatmap: dot product between the DiT's output-space
    image vectors and concept vectors (ConceptAttention-style), one channel
    per concept (here: "persons", "background"). This is the 2-channel
    "heatmap" half of the segmentor's combined input feature (Eq. 3 in the
    paper) -- the self-attention map alone (below) is the other half.
    """
    img_vecs = attention_dict["output_space_image_vectors"]     # [T, L, B, P, D]
    concept_vecs = attention_dict["output_space_concept_vectors"]  # [T, L, B, C, D]

    heatmap = einops.einsum(
        img_vecs, concept_vecs,
        "t l b p d, t l b c d -> t l b c p",
    )
    heatmap_2d = einops.reduce(
        heatmap, "t l b c (h w) -> t l c h w",
        reduction="mean", h=32, w=32,
    )
    mn = heatmap_2d.amin(dim=(-2, -1), keepdim=True)
    mx = heatmap_2d.amax(dim=(-2, -1), keepdim=True)
    return (heatmap_2d - mn) / (mx - mn + 1e-6)


def bin_attention(attention_dict: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Average the 19 FLUX double-stream layers into 4 bins (0-4, 5-9, 10-14, 15-18)
    for both the image self-attention maps and the concept heatmaps.
    """
    raw = attention_dict["img_self_attn"]  # [T, L, B, H, h, w]

    attn_bins = torch.stack([
        raw[:, 0:5,   :, :, :, :].mean(dim=(1, 2, 3)),
        raw[:, 5:10,  :, :, :, :].mean(dim=(1, 2, 3)),
        raw[:, 10:15, :, :, :, :].mean(dim=(1, 2, 3)),
        raw[:, 15:19, :, :, :, :].mean(dim=(1, 2, 3)),
    ], dim=1).to(torch.float16).cpu()  # [T, 4, 1024, 1024]

    concept_hm = _concept_heatmaps(attention_dict)  # [T, L, C, 32, 32]
    heatmap_bins = torch.stack([
        concept_hm[:, 0:5,   :, :, :].mean(dim=1),
        concept_hm[:, 5:10,  :, :, :].mean(dim=1),
        concept_hm[:, 10:15, :, :, :].mean(dim=1),
        concept_hm[:, 15:19, :, :, :].mean(dim=1),
    ], dim=1).to(torch.float16).cpu()  # [T, 4, C, 32, 32]

    return attn_bins, heatmap_bins


class DETRSegmentor:
    """
    Loads the trained instance segmentor and runs it on live features
    extracted from one denoising step (via bin_attention above), returning
    boolean instance masks. No NMS -- K is simply however many queries
    clear the confidence threshold (Section 4.1).
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str | torch.device = "cuda",
        conf_threshold: float = 0.5,
    ):
        self.device = torch.device(device)
        self.conf_threshold = conf_threshold

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        args = ckpt["args"]

        self.unified = args.get("unified", False)
        self.feature_type = args.get("feature_type", "attn")
        # `layer_bins` may be absent OR explicitly None depending on the
        # checkpoint -- both cases fall back to the single layer_bin_idx.
        self._bins = args.get("layer_bins") or [args.get("layer_bin_idx", 2)]
        if self.unified:
            self._t_schedule = flux_denoising_schedule(args.get("num_timesteps", 21))

        # "attn" checkpoints see the self-attention map only; "combined" ones also
        # get the 2-channel concept heatmap for each bin.
        per_bin_channels = 1024 if self.feature_type == "attn" else 1026
        in_ch = per_bin_channels * len(self._bins)
        self.model = InstanceQueryModel(
            in_channels=in_ch,
            num_queries=args.get("num_queries", 8),
            embed_dim=args.get("embed_dim", 128),
            num_heads=args.get("num_heads", 4),
            num_decoder_layers=args.get("num_decoder_layers", 2),
            base_channels=args.get("base_channels", 32),
            use_t_cond=self.unified,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @staticmethod
    def _normalize(t: torch.Tensor) -> torch.Tensor:
        mn = t.flatten(1).min(dim=1).values[:, None, None]
        mx = t.flatten(1).max(dim=1).values[:, None, None]
        return (t - mn) / (mx - mn + 1e-6)

    def _extract_features(self, attn_bins, heatmap_bins, time_idx: int) -> torch.Tensor:
        parts = []
        for b in self._bins:
            attn = self._normalize(attn_bins[time_idx, b].float().T.reshape(1024, 32, 32))
            if self.feature_type == "attn":
                parts.append(attn)  # [1024, 32, 32] -- self-attention only, no concept heatmap
            else:
                hmap = self._normalize(heatmap_bins[time_idx, b].float())
                parts.append(torch.cat([hmap, attn], dim=0))  # [1026, 32, 32]
        return torch.cat(parts, dim=0)

    def segment(self, features_dict: dict, time_idx: int = 0) -> torch.Tensor:
        """
        features_dict: {"attn_bins": [T,4,1024,1024]} for self-attn-only
        checkpoints, plus "heatmap_bins": [T,4,2,32,32] for "combined" ones.
        Returns: [K, 32, 32] bool mask tensor on CPU (K may be 0).
        """
        attn_bins = features_dict["attn_bins"]
        heatmap_bins = features_dict.get("heatmap_bins")
        features = self._extract_features(attn_bins, heatmap_bins, time_idx).to(self.device)

        t_val_tensor = None
        if self.unified:
            t_val_tensor = torch.tensor([self._t_schedule[time_idx]], device=self.device)

        with torch.no_grad():
            conf, _, masks = self.model(features.unsqueeze(0), t_val_tensor)
        conf, masks = conf[0], masks[0]

        keep = conf > self.conf_threshold
        if keep.sum() == 0:
            return torch.zeros(0, 32, 32, dtype=torch.bool)
        return (masks[keep] > 0.5).cpu()
