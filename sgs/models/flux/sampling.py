import math
from typing import Callable

from tqdm import tqdm
import torch
from einops import rearrange, repeat
from torch import Tensor
from .modules.conditioner import HFEmbedder

def get_noise(
    num_samples: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
):
    return torch.randn(
        num_samples,
        16,
        # allow for packing
        2 * math.ceil(height / 16),
        2 * math.ceil(width / 16),
        device=device,
        dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(seed),
    )

def prepare(t5: HFEmbedder, clip: HFEmbedder, img: Tensor, prompt: str | list[str], restrict_clip_guidance=False) -> dict[str, Tensor]:
    bs, c, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    if isinstance(prompt, str):
        prompt = [prompt]
    txt = t5(prompt)
    if txt.shape[0] == 1 and bs > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bs)
    txt_ids = torch.zeros(bs, txt.shape[1], 3)

    if restrict_clip_guidance:
        vec = clip("")
    else:
        vec = clip(prompt)
    if vec.shape[0] == 1 and bs > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bs)

    return {
        "img": img,
        "img_ids": img_ids.to(img.device),
        "txt": txt.to(img.device),
        "txt_ids": txt_ids.to(img.device),
        "vec": vec.to(img.device),
    }

def time_shift(mu: float, sigma: float, t: Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)

def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(
    num_steps: int,
    image_seq_len: int,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
    shift: bool = True,
) -> list[float]:
    # extra step for zero
    timesteps = torch.linspace(1, 0, num_steps + 1)

    # shifting the schedule to favor high timesteps for higher signal images
    if shift:
        # estimate mu based on linear estimation between two points
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)

    return timesteps.tolist()


def per_instance_ea_steering(
        model,
        img: Tensor,
        img_ids: Tensor,
        txt: Tensor,
        txt_ids: Tensor,
        vec: Tensor,
        timesteps: list[float],
        ea_attr_vecs: dict,
        demographics: list,
        ea_alpha: float,
        diversity_strength: float,
        detect_start: int,
        detect_end: int,
        guidance: float,
        detr=None,
        assign_seed: int = 0,
        pre_assigned_attrs: list[str] | None = None,
        concepts: Tensor = None,
        concept_ids: Tensor = None,
        concept_vec: Tensor = None,
        joint_attention_kwargs=None,
        on_step=None,
):
    """
    SGS denoising loop for FLUX.1-dev (Algorithm 1 of the paper).

    At step `detect_start` the segmentor predicts one mask per person from the
    DiT's own attention features. For every step in [detect_start, detect_end)
    one extra forward pass is run per person with

        txt = zeros_like(txt)                        (T5 sequence silenced)
        y   = vec + ea_alpha * ea_attr_vecs[attr_i]  (shifted CLIP pooled vector)

    and the difference to the base prediction is added inside that person's mask:

        final = base + diversity_strength * sum_i (fair_i - base) * mask_i

    Passing detect_start >= number of steps gives the unsteered baseline.

    on_step(i, t, x_t, velocity), if given, is called before every Euler update.

    Returns (latents, masks_32 [K,32,32] or None, assigned_attrs, K).
    """
    from ea_vectors import assign_demographics

    guidance_vec = torch.full((img.shape[0],), guidance,
                              device=img.device, dtype=img.dtype)
    txt_zeros = torch.zeros_like(txt)   # silenced T5 — used in every fair pass

    cached_mask_flat = None
    masks_32_saved   = None
    assigned_attrs   = []
    k_detected       = 0
    iteration        = 0

    for i, (t_curr, t_prev) in enumerate(tqdm(zip(timesteps[:-1], timesteps[1:]))):
        t_vec = torch.full((img.shape[0],), t_curr,
                           dtype=img.dtype, device=img.device)

        # Base pass keeps the real T5 sequence; only the fair passes silence it.
        pred, attn = model(
            img=img,
            img_ids=img_ids,
            txt=txt,
            txt_ids=txt_ids,
            concepts=concepts,
            concept_ids=concept_ids,
            concept_vec=concept_vec,
            y=vec,
            timesteps=t_vec,
            guidance=guidance_vec,
            iteration=iteration,
            joint_attention_kwargs=joint_attention_kwargs,
            get_image_self_attention=(i == detect_start),
        )

        # Detect people once; the masks are reused for the whole steering window.
        if i == detect_start:
            from detr_runtime import bin_attention
            wrapped = {k: v.unsqueeze(0) for k, v in attn.items() if v is not None}
            attn_bins, heatmap_bins = bin_attention(wrapped)
            masks_32 = detr.segment(
                {"attn_bins": attn_bins, "heatmap_bins": heatmap_bins},
                time_idx=0,
            )
            k_detected = masks_32.shape[0]

            if k_detected > 0:
                masks_32_saved = masks_32.cpu()
                if pre_assigned_attrs is not None:
                    assigned_attrs = list(pre_assigned_attrs[:k_detected])
                else:
                    assigned_attrs = assign_demographics(
                        k_detected, demographics, seed=assign_seed
                    )
                cached_mask_flat = [
                    masks_32[ki].to(dtype=img.dtype)
                                  .reshape(1, -1).to(img.device)
                    for ki in range(k_detected)
                ]
            else:
                cached_mask_flat = []

        in_window = detect_start <= i < detect_end

        if in_window and k_detected > 0:
            final_pred = pred.clone()
            for ki in range(k_detected):
                modified_vec = vec + ea_alpha * ea_attr_vecs[assigned_attrs[ki]]
                pred_fair, _ = model(
                    img=img,
                    img_ids=img_ids,
                    txt=txt_zeros,           # T5 sequence silenced
                    txt_ids=txt_ids,
                    concepts=concepts,
                    concept_ids=concept_ids,
                    concept_vec=concept_vec,
                    y=modified_vec.to(img.dtype),   # EA-shifted CLIP pooled
                    timesteps=t_vec,
                    guidance=guidance_vec,
                    iteration=iteration,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
                sv = pred_fair - pred
                final_pred = (final_pred
                              + sv * cached_mask_flat[ki].unsqueeze(-1)
                              * diversity_strength)
        else:
            final_pred = pred

        if on_step is not None:
            on_step(i, t_curr, img, final_pred)
        img = img + (t_prev - t_curr) * final_pred

        iteration += 1

    return img, masks_32_saved, assigned_attrs, k_detected


def unpack(x: Tensor, height: int, width: int) -> Tensor:
    return rearrange(
        x,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=math.ceil(height / 16),
        w=math.ceil(width / 16),
        ph=2,
        pw=2,
    )
