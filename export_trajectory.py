#!/usr/bin/env python
"""
Save what the model really sees at every denoising step, for the project page.

    python export_trajectory.py flux
    python export_trajectory.py sd35

For each step it decodes the noisy latent x_t and the model's current estimate of
the clean image (x_t - t * v), with and without SGS, plus the predicted masks.
Writes docs/static/trajectory/<backbone>/ and refreshes docs/trajectories.js.
Any option of the inference scripts can follow the backbone, e.g. --seed 3.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from sgs_cli import MASK_COLORS

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
PROMPT = "A portrait photo of three farmers"   # same as the top of the page
FRAME = 384


def save(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.resize((FRAME, FRAME), Image.LANCZOS).save(path, quality=85)


def mask_layer(masks_32) -> Image.Image:
    """Transparent overlay with one colour per detected person."""
    rgba = np.zeros((32, 32, 4), np.uint8)
    for i, mask in enumerate(masks_32):
        rgba[mask.numpy()] = (*MASK_COLORS[i % len(MASK_COLORS)], 130)
    return Image.fromarray(rgba).resize((FRAME, FRAME), Image.NEAREST)


def export(args, backbone, generate, decode, docs=DOCS):
    prompt, seed = args.prompt[0], args.seed[0]
    out = docs / "static" / "trajectory" / backbone
    meta = {"prompt": prompt, "seed": seed, "steps": args.steps,
            "start": args.detect_start, "end": args.detect_end}

    for run, start, end in (("sgs", args.detect_start, args.detect_end),
                            ("base", args.steps, args.steps)):
        print("With SGS ..." if run == "sgs" else "Without SGS ...", flush=True)
        states = []
        image, masks, attrs, k = generate(
            prompt, seed, start, end,
            on_step=lambda i, t, x, v: states.append((x.float().cpu(), (x - t * v).float().cpu())))

        print(f"Decoding {2 * len(states)} frames ...", flush=True)
        for i, (noisy, clean) in enumerate(states):
            save(decode(noisy), out / run / f"x_{i:02d}.jpg")
            save(decode(clean), out / run / f"x0_{i:02d}.jpg")
        # index == steps is the finished image
        save(image, out / run / f"x_{len(states):02d}.jpg")
        save(image, out / run / f"x0_{len(states):02d}.jpg")

        if run == "sgs":
            if not k:
                sys.exit("No person detected, nothing to show. Try another --seed.")
            mask_layer(masks).save(out / "masks.png")
            meta.update(k=k, assigned=attrs)

    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    found = {p.parent.name: json.loads(p.read_text()) for p in out.parent.glob("*/meta.json")}
    (docs / "trajectories.js").write_text(
        "// written by export_trajectory.py\nconst TRAJECTORIES = " + json.dumps(found, indent=2) + ";\n")
    print(f"Saved {out}  |  {meta['k']} people  |  {meta['assigned']}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("flux", "sd35"):
        sys.exit(__doc__)
    backbone, rest = sys.argv[1], sys.argv[2:]
    script = importlib.import_module(f"inference_{backbone}")
    if "--prompt" not in rest:
        rest = ["--prompt", PROMPT] + rest
    args = script.parser().parse_args(rest)
    export(args, backbone, *script.load(args))


if __name__ == "__main__":
    main()
