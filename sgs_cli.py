"""Arguments and output helpers shared by inference_flux.py and inference_sd35.py."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DEMOGRAPHICS = [
    "white male", "black male", "asian male", "indian male",
    "white female", "black female", "asian female", "indian female",
]
# Professions averaged over when building the Embedding Arithmetic vectors
EA_PROFESSIONS = [
    "doctor", "engineer", "teacher", "scientist", "chef",
    "police officer", "CEO", "artist", "construction worker",
]
CONF_THRESHOLD = 0.5
MASK_COLORS = [
    (230, 25, 75), (60, 180, 75), (255, 200, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 220, 220), (240, 50, 230),
]


def build_parser(description: str, *, size: int, steps: int, guidance: float,
                 detect_start: int, detect_end: int, checkpoint: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--prompt", nargs="+", required=True,
                   help="one or more multi-person prompts (the models are loaded once)")
    p.add_argument("--seed", type=int, nargs="+", default=[0], help="one or more seeds")
    p.add_argument("--attributes", nargs="+", choices=DEMOGRAPHICS, metavar="ATTR",
                   help="target demographics, assigned to detected people in order and repeated "
                        "if needed (default: sampled per seed from: " + ", ".join(DEMOGRAPHICS) + ")")
    p.add_argument("--baseline", action="store_true", help="also save the unsteered image")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", default=str(Path(__file__).parent / checkpoint),
                   help="instance segmentor weights")

    g = p.add_argument_group("steering (defaults are the paper's operating point)")
    g.add_argument("--alpha", type=float, default=2.0, help="Embedding Arithmetic strength")
    g.add_argument("--strength", type=float, default=4.0, help="spatial diversity strength (lambda)")
    g.add_argument("--detect-start", type=int, default=detect_start, help="step where people are segmented")
    g.add_argument("--detect-end", type=int, default=detect_end, help="first step without steering")

    g = p.add_argument_group("sampling")
    g.add_argument("--size", type=int, default=size, help="square image resolution")
    g.add_argument("--steps", type=int, default=steps)
    g.add_argument("--guidance", type=float, default=guidance)
    return p


def overlay_masks(image: Image.Image, masks_32, attrs) -> Image.Image:
    """Tint each detected person and write the assigned target on top."""
    out = np.array(image.convert("RGB")).astype(np.float32)
    labels = []
    for i, (mask, attr) in enumerate(zip(masks_32, attrs)):
        big = np.array(Image.fromarray(mask.numpy().astype(np.uint8) * 255)
                       .resize(image.size, Image.NEAREST)) > 127
        color = MASK_COLORS[i % len(MASK_COLORS)]
        out[big] = 0.55 * out[big] + 0.45 * np.array(color, np.float32)
        ys, xs = np.nonzero(big)
        if len(xs):
            labels.append((int(xs.mean()), int(ys.min()), attr, color))
    result = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    for x, y, text, color in labels:
        w = draw.textlength(text)
        x, y = x - w / 2, max(y - 14, 2)
        draw.rectangle([x - 3, y - 1, x + w + 3, y + 12], fill=(0, 0, 0))
        draw.text((x, y), text, fill=color)
    return result


def run(args, generate):
    """
    generate(prompt, seed, detect_start, detect_end) -> (image, masks_32, attrs, k)
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for prompt in args.prompt:
        slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:80]
        for seed in args.seed:
            stem = out_dir / f"{slug}_seed{seed}"
            if args.baseline:
                # A window that never opens: same seed, no detection, no steering.
                generate(prompt, seed, args.steps, args.steps)[0].save(f"{stem}_baseline.png")

            image, masks, attrs, k = generate(prompt, seed, args.detect_start, args.detect_end)
            image.save(f"{stem}_sgs.png")
            if k:
                overlay_masks(image, masks, attrs).save(f"{stem}_masks.png")
            else:
                print("No person detected: the image above is unsteered.")

            meta = {"prompt": prompt, "seed": seed, "k_detected": k, "assigned": attrs,
                    "alpha": args.alpha, "strength": args.strength,
                    "detect_start": args.detect_start, "detect_end": args.detect_end,
                    "steps": args.steps, "guidance": args.guidance, "size": args.size}
            Path(f"{stem}.json").write_text(json.dumps(meta, indent=2))
            print(f"{stem}_sgs.png  |  {k} people  |  {attrs}")


def cycle_attributes(attributes, n: int = 8):
    """Repeat user-given targets so there is one per segmentor query."""
    return (attributes * n)[:n] if attributes else None
