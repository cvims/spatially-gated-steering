"""FLUX.1-dev generator with per-instance SGS steering."""

import torch
from einops import rearrange
from PIL import Image

from models.flux.sampling import get_noise, get_schedule, prepare, unpack, per_instance_ea_steering
from models.flux.util import configs, load_ae, load_clip, load_t5

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_sft

from modified_double_stream_block import ModifiedDoubleStreamBlock
from modified_flux_dit import ModifiedFluxDiT
from utils import embed_concepts

def load_flow_model(
    name: str, 
    device: str | torch.device = "cuda", 
    hf_download: bool = True, 
    attention_block_class=ModifiedDoubleStreamBlock,
    dit_class=ModifiedFluxDiT
):
    # Loading Flux
    print("Init model")
    ckpt_path = configs[name].ckpt_path
    if (
        ckpt_path is None
        and configs[name].repo_id is not None
        and configs[name].repo_flow is not None
        and hf_download
    ):
        ckpt_path = hf_hub_download(configs[name].repo_id, configs[name].repo_flow)

    with torch.device("meta" if ckpt_path is not None else device):
        model = dit_class(configs[name].params, attention_block_class=attention_block_class).to(torch.bfloat16)

    if ckpt_path is not None:
        print("Loading checkpoint")
        # load_sft doesn't support torch.device
        sd = load_sft(ckpt_path, device=str(device))
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        # print_load_warning(missing, unexpected)

    return model

def get_models(
    name: str, 
    device: torch.device, 
    offload: bool, 
    is_schnell: bool, 
    attention_block_class=ModifiedDoubleStreamBlock,
    dit_class=ModifiedFluxDiT
):
    t5 = load_t5(device, max_length=256 if is_schnell else 512)
    print("t5 loaded")
    clip = load_clip(device)
    print("clip loaded")
    model = load_flow_model(name, device="cpu" if offload else device, attention_block_class=attention_block_class, dit_class=dit_class)
    print("DiT loaded")
    ae = load_ae(name, device="cpu" if offload else device)
    print("ae loaded")
    return model, ae, t5, clip, None

class FluxGenerator():

    def __init__(
        self, 
        model_name: str, 
        device: str, 
        offload: bool, 
        attention_block_class=ModifiedDoubleStreamBlock,
        dit_class=ModifiedFluxDiT
    ):
        self.device = torch.device(device)
        self.offload = offload
        self.model_name = model_name
        self.is_schnell = model_name == "flux-schnell"
        self.model, self.ae, self.t5, self.clip, self.nsfw_classifier = get_models(
            model_name,
            device=self.device,
            offload=self.offload,
            is_schnell=self.is_schnell,
            attention_block_class=attention_block_class,
            dit_class=dit_class
        )

    @torch.no_grad()
    def ea_instance_steering_image(
        self,
        prompt: str,
        ea_attr_vecs: dict,
        demographics: list,
        ea_alpha: float,
        diversity_strength: float,
        detect_start: int,
        detect_end: int,
        seed: int,
        detr=None,
        assign_seed: int = 0,
        pre_assigned_attrs: list[str] | None = None,
        concepts: list = None,
        width: int = 512,
        height: int = 512,
        num_steps: int = 21,
        guidance: float = 4.5,
        on_step=None,
    ):
        """
        Generate one image with SGS.

        Returns (image, masks_32 [K,32,32] or None, assigned_attrs, K).
        detect_start >= num_steps gives the unsteered baseline.
        """
        if concepts is None:
            concepts = ["persons", "background"]

        seed = int(seed)
        x = get_noise(1, height, width,
                      device=self.device, dtype=torch.bfloat16, seed=seed)
        timesteps = get_schedule(num_steps,
                                 x.shape[-1] * x.shape[-2] // 4,
                                 shift=(not self.is_schnell))

        if self.offload:
            self.t5, self.clip = self.t5.to(self.device), self.clip.to(self.device)

        inp = prepare(t5=self.t5, clip=self.clip, img=x, prompt=prompt)

        concept_embeddings, concept_ids, concept_vec_emb = embed_concepts(
            self.clip, self.t5, concepts
        )
        inp["concepts"]    = concept_embeddings.to(x.device)
        inp["concept_ids"] = concept_ids.to(x.device)
        inp["concept_vec"] = concept_vec_emb.to(x.device)

        if self.offload:
            self.t5, self.clip = self.t5.cpu(), self.clip.cpu()
            torch.cuda.empty_cache()
            self.model = self.model.to(self.device)

        for param in self.model.parameters():
            if param.is_inference():
                param.data = param.data.clone()

        x, masks_32, assigned_attrs, k_detected = per_instance_ea_steering(
            model=self.model,
            img=inp["img"],
            img_ids=inp["img_ids"],
            txt=inp["txt"],
            txt_ids=inp["txt_ids"],
            vec=inp["vec"],
            timesteps=timesteps,
            ea_attr_vecs=ea_attr_vecs,
            demographics=demographics,
            ea_alpha=ea_alpha,
            diversity_strength=diversity_strength,
            detect_start=detect_start,
            detect_end=detect_end,
            guidance=guidance,
            detr=detr,
            assign_seed=assign_seed,
            on_step=on_step,
            pre_assigned_attrs=pre_assigned_attrs,
            concepts=inp["concepts"],
            concept_ids=inp["concept_ids"],
            concept_vec=inp["concept_vec"],
        )

        self.model.cpu()
        torch.cuda.empty_cache()
        self.ae.decoder.to(self.device)

        x = unpack(x.float(), height, width)
        x = self.ae.decode(x.to(torch.float32).to(self.device))

        self.ae.decoder.cpu()
        torch.cuda.empty_cache()
        self.model.to(self.device)

        x = x.clamp(-1, 1)
        x = rearrange(x[0], "c h w -> h w c")
        image = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())

        return image, masks_32, assigned_attrs, k_detected
