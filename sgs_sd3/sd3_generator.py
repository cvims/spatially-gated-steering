"""SD3.5-Large pipeline with the feature-capturing transformer from dit_block.py."""

import torch
from diffusers import StableDiffusion3Pipeline

from dit_block import SGSSD3Transformer2DModel


# Copied from FLUX/SD3's own shift-schedule helper (models/flux/sampling.py
# uses the same functional form via get_schedule's `shift` argument).
def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


class SD3Generator:
    def __init__(self, model_id: str, device: str, dtype=torch.bfloat16):
        self.device = torch.device(device)
        transformer = SGSSD3Transformer2DModel.from_pretrained(
            model_id, subfolder="transformer", torch_dtype=dtype
        )
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_id, transformer=transformer, torch_dtype=dtype, use_safetensors=True
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe = self.pipe.to(self.device)

    def encode_concepts(self, concepts: list[str]) -> torch.Tensor:
        """Encode concept words through the same CLIP-L/CLIP-G/T5 stack as the
        real prompt (matches ConceptAttention.sd3.pipeline.encode_concepts)."""
        concept_prompt = " ".join(concepts)
        concept_embeds, _, _, _ = self.pipe.encode_prompt(
            prompt=concept_prompt, prompt_2=concept_prompt, prompt_3=concept_prompt,
            device=self.device, do_classifier_free_guidance=False,
        )
        return concept_embeds[:, : len(concepts) + 1]
