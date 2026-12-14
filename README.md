# Spatially Gated Steering (SGS)

**Spatially Gated Demographic Steering for Debiasing Multi-Person Text-to-Image Generation** (WACV 2027)

Venkatesh Thirugnana Sambandham, Torsten Schön\
Technische Hochschule Ingolstadt

[Project page](https://cvims.github.io/spatially-gated-steering/) · [arXiv](https://arxiv.org/abs/2610.29651)

![Baseline (left) and SGS (right), same prompt and seed](docs/static/teaser.jpg)

Global debiasing applies one demographic correction to the whole image. SGS finds each person from the
diffusion transformer's own attention maps during generation, and steers every person independently inside
their own mask. No fine-tuning, inversion or layout input is needed.

This repository has the inference code for **FLUX.1-dev** and **Stable Diffusion 3.5 Large**, with the
trained instance segmentors for both.

## Setup

```bash
git clone https://github.com/cvims/spatially-gated-steering
cd spatially-gated-steering
conda create -n sgs python=3.12 && conda activate sgs
pip install -r requirements.txt
huggingface-cli login
```

FLUX.1-dev and SD3.5-Large are gated: accept their licences on Hugging Face first. Weights download on
first use. If you already have the FLUX files, set `FLUX_DEV=/path/flux1-dev.safetensors` and
`AE=/path/ae.safetensors`.

## Inference

```bash
python inference_flux.py --prompt "A portrait photo of three farmers" --seed 0 --baseline
python inference_sd35.py --prompt "A portrait photo of three farmers" --seed 0 --baseline
```

Each run writes to `outputs/`:

| File | Content |
|---|---|
| `*_sgs.png` | the steered image |
| `*_masks.png` | detected people and their assigned targets |
| `*_baseline.png` | same seed without steering (with `--baseline`) |
| `*.json` | settings, number of people, assignments |

Useful options:

```bash
# choose the targets yourself, in detection order
python inference_flux.py --prompt "A group of two nurses" --attributes "black male" "asian female"

# several prompts and seeds with one model load
python inference_flux.py --prompt "A photo of three lawyers" "A photo of four cooks" --seed 0 1 2
```

Defaults are the settings used in the paper:

| | FLUX.1-dev | SD3.5-Large |
|---|---|---|
| Resolution | 512 | 1024 |
| Steps / guidance | 21 / 4.5 | 28 / 3.5 |
| Steering window `[detect-start, detect-end)` | 4 to 10 | 4 to 24 |
| `--alpha` / `--strength` | 2.0 / 4.0 | 2.0 / 4.0 |

Developed on an NVIDIA RTX A6000 (48 GB). SGS adds one forward pass per person for each step in the
window, so the longer SD3.5 window is considerably slower than FLUX.

## Project page frames

The "How it works" panel shows real per-step output once you export it (one run per backbone):

```bash
python export_trajectory.py flux
python export_trajectory.py sd35
```

## Results

30 occupations × 5 templates × 2–4 people × 10 seeds (4,500 images per method and backbone).
The prompts are in [prompts/prompt_templates.py](prompts/prompt_templates.py).

| | H_ix ↑ (FLUX) | DR race ↓ (FLUX) | H_ix ↑ (SD3.5) | DR race ↓ (SD3.5) |
|---|---|---|---|---|
| Baseline | 0.524 | 0.748 | 0.549 | 0.615 |
| Embedding Arithmetic | 0.285 | **0.080** | 0.319 | **0.069** |
| SGS | **0.794** | 0.299 | **0.832** | 0.306 |

All methods and metrics are on the project page.

## Layout

```
inference_flux.py    inference_sd35.py    sgs_cli.py    export_trajectory.py
sgs/                 FLUX model, steering loop, segmentor runtime, Embedding Arithmetic vectors
sgs_sd3/             SD3.5 transformer with feature capture, steering loop
checkpoints/         instance segmentors
prompts/             benchmark occupations and templates
docs/                project page (GitHub Pages)
```

## Intended use

SGS changes the apparent demographics of generated people regardless of what the prompt asks for, so a
prompt like "four male doctors" is redistributed too. The paper evaluates two genders and four race
categories, limited by classifier reliability and dataset labels.

## Citation

```bibtex
@misc{sambandham2026spatiallygateddemographicsteering,
      title={Spatially Gated Demographic Steering for Debiasing Multi-Person Text-to-Image Generation},
      author={Venkatesh Thirugnana Sambandham and Torsten Schon},
      year={2026},
      eprint={2610.29651},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.29651},
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). Parts derived from other projects
keep their original licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md). Model weights have their own terms.
