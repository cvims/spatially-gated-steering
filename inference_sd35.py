#!/usr/bin/env python
"""
SGS inference on Stable Diffusion 3.5 Large.

    python inference_sd35.py --prompt "A portrait photo of three farmers" --seed 0 --baseline

The model is fetched from Hugging Face (gated: accept the licence, then
`huggingface-cli login`).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# sgs_sd3 first; sgs provides the segmentor runtime and the EA vectors
sys.path[:0] = [str(ROOT / "sgs_sd3"), str(ROOT / "sgs")]

from sgs_cli import (CONF_THRESHOLD, DEMOGRAPHICS, EA_PROFESSIONS,  # noqa: E402
                     build_parser, cycle_attributes, run)


def parser():
    p = build_parser(
        "Spatially Gated Steering on SD3.5-Large",
        size=1024, steps=28, guidance=3.5, detect_start=4, detect_end=24,
        checkpoint="checkpoints/detr_sd35/best.pt",
    )
    p.add_argument("--model", default="stabilityai/stable-diffusion-3.5-large")
    return p


def load(args):
    """Load the models. Returns (generate, decode)."""
    import torch
    from common import CONCEPTS
    from detr_runtime import DETRSegmentor
    from ea_vectors import build_attribute_vectors
    from sd3_generator import SD3Generator
    from steering import per_instance_ea_steering_sd3, pooled_clip_encoder

    gen = SD3Generator(args.model, device=args.device)
    detr = DETRSegmentor(args.checkpoint, device=args.device, conf_threshold=CONF_THRESHOLD)
    concept_embeds = gen.encode_concepts(CONCEPTS)
    ea_vectors = build_attribute_vectors(
        clip=pooled_clip_encoder(gen.pipe, args.device), demographics=DEMOGRAPHICS,
        professions=EA_PROFESSIONS, device=torch.device(args.device),
    )

    def generate(prompt, seed, detect_start, detect_end, on_step=None):
        return per_instance_ea_steering_sd3(
            gen=gen, detr=detr, ea_vectors=ea_vectors, demographics=DEMOGRAPHICS,
            prompt=prompt, seed=seed, pre_assigned_attrs=cycle_attributes(args.attributes),
            ea_alpha=args.alpha, diversity_strength=args.strength,
            detect_start=detect_start, detect_end=detect_end,
            num_steps=args.steps, guidance=args.guidance, image_size=args.size,
            concept_embeds=concept_embeds, on_step=on_step,
        )

    @torch.no_grad()
    def decode(latents):
        vae = gen.pipe.vae
        x = latents.to(gen.device, dtype=vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
        return gen.pipe.image_processor.postprocess(vae.decode(x, return_dict=False)[0], output_type="pil")[0]

    return generate, decode


def main():
    args = parser().parse_args()
    run(args, load(args)[0])


if __name__ == "__main__":
    main()
