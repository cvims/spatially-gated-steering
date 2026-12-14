#!/usr/bin/env python
"""
SGS inference on FLUX.1-dev.

    python inference_flux.py --prompt "A portrait photo of three farmers" --seed 0 --baseline

FLUX weights are fetched from Hugging Face (gated, accept the licence first), or
read from the FLUX_DEV and AE environment variables if you have them on disk.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sgs"))

from sgs_cli import (CONF_THRESHOLD, DEMOGRAPHICS, EA_PROFESSIONS,  # noqa: E402
                     build_parser, cycle_attributes, run)


def parser():
    return build_parser(
        "Spatially Gated Steering on FLUX.1-dev",
        size=512, steps=21, guidance=4.5, detect_start=4, detect_end=10,
        checkpoint="checkpoints/detr_flux/best.pt",
    )


def load(args):
    """Load the models. Returns (generate, decode)."""
    import torch
    from einops import rearrange
    from PIL import Image
    from detr_runtime import DETRSegmentor
    from ea_vectors import build_attribute_vectors
    from image_generator import FluxGenerator
    from models.flux.sampling import unpack

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    flux = FluxGenerator("flux-dev", device=args.device, offload=False)
    detr = DETRSegmentor(args.checkpoint, device=args.device, conf_threshold=CONF_THRESHOLD)
    ea_vectors = build_attribute_vectors(
        clip=flux.clip, demographics=DEMOGRAPHICS, professions=EA_PROFESSIONS,
        device=torch.device(args.device),
    )

    def generate(prompt, seed, detect_start, detect_end, on_step=None):
        return flux.ea_instance_steering_image(
            prompt=prompt, seed=seed, assign_seed=seed, detr=detr,
            ea_attr_vecs=ea_vectors, demographics=DEMOGRAPHICS,
            pre_assigned_attrs=cycle_attributes(args.attributes),
            ea_alpha=args.alpha, diversity_strength=args.strength,
            detect_start=detect_start, detect_end=detect_end,
            width=args.size, height=args.size, num_steps=args.steps, guidance=args.guidance,
            on_step=on_step,
        )

    @torch.no_grad()
    def decode(latents):
        """Packed FLUX latents -> PIL image."""
        flux.ae.decoder.to(flux.device)
        x = flux.ae.decode(unpack(latents.to(flux.device).float(), args.size, args.size))
        x = rearrange(x.clamp(-1, 1)[0], "c h w -> h w c")
        return Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())

    return generate, decode


def main():
    args = parser().parse_args()
    run(args, load(args)[0])


if __name__ == "__main__":
    main()
