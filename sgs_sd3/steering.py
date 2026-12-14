"""
SGS per-instance steering for SD3.5-Large.

Same algorithm as the FLUX loop (sgs/models/flux/sampling.py): detect people once
at `detect_start`, then steer each of them independently until `detect_end`.
SD3.5 uses real classifier-free guidance, so:

  - base pass: the usual batch of 2 (unconditional + conditional)
  - fair pass: conditional only, with the pooled CLIP vector shifted
  - the masked difference is added to the conditional prediction, then CFG is applied
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sgs"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sgs" / "EA-LOST"))

from common import CONCEPTS, get_concept_heatmap, bin_layers  # noqa: E402
from detr_runtime import DETRSegmentor  # noqa: E402
from ea_vectors import assign_demographics  # noqa: E402
from sd3_generator import calculate_shift  # noqa: E402


# ---------------------------------------------------------------------------
# Detection: bin live features and run the segmentor
# ---------------------------------------------------------------------------

def bin_attention_sd3(img_self_attn: torch.Tensor, image_output_vectors: torch.Tensor,
                       concept_output_vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the SD3.5 segmentor input: 38 joint blocks averaged into 4 bins.
    The concept stream is [BOS, "persons", "background"]; BOS is dropped.

    img_self_attn          [L, 1024, 1024]
    image_output_vectors   [L, 1024, D]
    concept_output_vectors [L, 3, D]
    Returns attn_bins [1,4,1024,1024] and heatmap_bins [1,4,2,32,32].
    """
    attn_bins = bin_layers(img_self_attn).to(torch.float16)                                      # [4, 1024, 1024]
    heatmap = get_concept_heatmap(image_output_vectors.float(), concept_output_vectors.float())  # [L, 3, 32, 32]
    heatmap = heatmap[:, 1:]                                                                      # drop BOS -> [L, 2, 32, 32]
    heatmap_bins = bin_layers(heatmap).to(torch.float16)                                          # [4, 2, 32, 32]
    return attn_bins.unsqueeze(0), heatmap_bins.unsqueeze(0)


def detect_instances_sd3(detr: DETRSegmentor, img_self_attn, image_output_vectors, concept_output_vectors) -> torch.Tensor:
    """Returns masks_32: [K, 32, 32] bool CPU (K may be 0)."""
    attn_bins, heatmap_bins = bin_attention_sd3(img_self_attn, image_output_vectors, concept_output_vectors)
    return detr.segment({"attn_bins": attn_bins, "heatmap_bins": heatmap_bins}, time_idx=0)


# ---------------------------------------------------------------------------
# Per-instance windowed steering loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def per_instance_ea_steering_sd3(
    gen, detr: DETRSegmentor, ea_vectors: dict, demographics: list[str],
    prompt: str,
    ea_alpha: float,
    diversity_strength: float,
    detect_start: int,
    detect_end: int,
    seed: int,
    num_steps: int = 28,
    guidance: float = 3.5,
    image_size: int = 1024,
    concept_embeds: torch.Tensor = None,
    assign_seed: int | None = None,
    pre_assigned_attrs: list[str] | None = None,
    on_step=None,
):
    """
    Returns (image, masks_32, assigned_attrs, k_detected), like
    FluxGenerator.ea_instance_steering_image(). Passing detect_start >= num_steps
    gives the unsteered baseline.
    """
    pipe = gen.pipe
    device = gen.device
    assign_seed = seed if assign_seed is None else assign_seed
    if concept_embeds is None:
        concept_embeds = gen.encode_concepts(CONCEPTS)

    prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = pipe.encode_prompt(
        prompt=prompt, prompt_2=prompt, prompt_3=prompt, device=device, do_classifier_free_guidance=True,
    )
    hs_cfg = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    pool_cfg = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
    concept_embeds_batched = concept_embeds.expand(2, -1, -1)

    generator = torch.Generator(device=device).manual_seed(int(seed))
    num_channels_latents = pipe.transformer.config.in_channels
    latents = pipe.prepare_latents(1, num_channels_latents, image_size, image_size, prompt_embeds.dtype, device, generator)

    image_seq_len = (latents.shape[-1] // pipe.transformer.config.patch_size) * (latents.shape[-2] // pipe.transformer.config.patch_size)
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256), pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5), pipe.scheduler.config.get("max_shift", 1.15),
    )
    pipe.scheduler.set_timesteps(num_steps, device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps

    masks_32 = None
    k_detected = 0
    assigned_attrs = []
    mask_latents = None

    for i, t in enumerate(tqdm(timesteps, desc="denoising")):
        latent_model_input = torch.cat([latents] * 2)
        timestep = t.expand(latent_model_input.shape[0])

        noise_pred, step_dict = pipe.transformer(
            hidden_states=latent_model_input, timestep=timestep,
            encoder_hidden_states=hs_cfg, concept_hidden_states=concept_embeds_batched,
            pooled_projections=pool_cfg, return_dict=False,
        )
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)

        # ── Detection at detect_start ────────────────────────────────────────
        if i == detect_start:
            img_self_attn = step_dict["img_self_attn"][:, -1]              # [L, 1024, 1024] -- cond branch only
            image_vecs = step_dict["image_output_vectors"][:, -1]          # [L, 1024, D]
            concept_vecs = step_dict["concept_output_vectors"][:, -1]      # [L, 3, D]
            masks_32 = detect_instances_sd3(detr, img_self_attn, image_vecs, concept_vecs)
            k_detected = masks_32.shape[0]

            if k_detected > 0:
                assigned_attrs = (
                    list(pre_assigned_attrs[:k_detected]) if pre_assigned_attrs
                    else assign_demographics(k_detected, demographics, seed=assign_seed)
                )
                lh, lw = latents.shape[-2], latents.shape[-1]
                mask_latents = [
                    F.interpolate(masks_32[ki].float()[None, None], size=(lh, lw), mode="nearest")[0, 0]
                        .to(device=device, dtype=noise_pred_text.dtype)
                    for ki in range(k_detected)
                ]

        # ── Per-instance steering (in window) ────────────────────────────────
        in_window = detect_start <= i < detect_end
        if in_window and k_detected > 0:
            steered_text = noise_pred_text.clone()
            for ki, attr in enumerate(assigned_attrs):
                ea_pool = pooled_prompt_embeds + ea_alpha * ea_vectors[attr].to(
                    device=device, dtype=pooled_prompt_embeds.dtype
                )
                # Unlike FLUX, the CLIP+T5 sequence is left untouched here:
                # only the pooled vector is shifted.
                noise_pred_fair, _ = pipe.transformer(
                    hidden_states=latents, timestep=t.expand(1),
                    encoder_hidden_states=prompt_embeds, concept_hidden_states=concept_embeds,
                    pooled_projections=ea_pool, return_dict=False,
                )
                sv = noise_pred_fair - noise_pred_text
                steered_text = steered_text + sv * mask_latents[ki].unsqueeze(0) * diversity_strength

            noise_pred_final = noise_pred_uncond + guidance * (steered_text - noise_pred_uncond)
        else:
            noise_pred_final = noise_pred_uncond + guidance * (noise_pred_text - noise_pred_uncond)

        if on_step is not None:
            on_step(i, float(pipe.scheduler.sigmas[i]), latents, noise_pred_final)
        latents = pipe.scheduler.step(noise_pred_final, t, latents, return_dict=False)[0]

    latents = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    image = pipe.vae.decode(latents, return_dict=False)[0]
    image = pipe.image_processor.postprocess(image, output_type="pil")[0]

    return image, masks_32, assigned_attrs, k_detected


def pooled_clip_encoder(pipe, device):
    """CLIP-L + CLIP-G pooled embedding (2048-d), used to build the EA vectors."""
    @torch.no_grad()
    def _encode(texts):
        _, pooled_l = pipe._get_clip_prompt_embeds(prompt=texts, device=device, clip_model_index=0)
        _, pooled_g = pipe._get_clip_prompt_embeds(prompt=texts, device=device, clip_model_index=1)
        return torch.cat([pooled_l, pooled_g], dim=-1)
    return _encode
