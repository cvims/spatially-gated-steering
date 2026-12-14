"""
SGS SD3.5 DiT block — adapted from the upstream ConceptAttention repo
(concept_attention/sd3/dit_block.py, https://github.com/helblazer811/ConceptAttention),
which is itself a diffusers-compatible drop-in replacement for
`diffusers.models.transformers.SD3Transformer2DModel`.

Two changes relative to the upstream ConceptAttention block:

1. `img_self_attn`: an *isolated* image self-attention map (image query/key only,
   softmax normalized over image tokens alone), matching how FLUX.1-dev's own
   pipeline computes it (models/flux/modules -> modified_double_stream_block.py).
   This is the SGS-specific signal used for instance-segmentation DETR training;
   it is not part of upstream ConceptAttention, which only tracks concept/image
   output-space vectors.
2. Everything unrelated to a pure txt2img forward pass (IP-adapter, ControlNet
   residuals, LoRA scaling, gradient checkpointing, `skip_layers`) is dropped to
   keep this file auditable; the attention math itself is unchanged from upstream.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormContinuous, AdaLayerNormZero, SD35AdaLayerNormZeroX
from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings, PatchEmbed
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from common import pool_self_attn, pool_tokens


class SGSJointAttnProcessor:
    """
    Explicit (non-fused) joint attention processor for SD3's JointTransformerBlock.

    Reused for two different attention operations per block (real text<->image,
    and concept<->image) since it operates purely on whatever `hidden_states` /
    `encoder_hidden_states` it is given — both calls share the same `attn` module
    (i.e. the same to_q/to_k/to_v/add_q_proj/... weights), matching the design in
    FLUX.1-dev's modified_double_stream_block.py where concept tokens are routed
    through the *text* stream's own projections rather than dedicated ones.
    """

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Requires PyTorch >= 2.0 for scaled_dot_product_attention.")

    @torch.no_grad()
    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        compute_img_self_attn: bool = False,
        **kwargs,
    ):
        residual = hidden_states
        batch_size = hidden_states.shape[0]

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        img_self_attn = None
        if compute_img_self_attn:
            # Isolated image self-attention: image query/key only, softmax
            # normalized purely over image tokens (rows sum to 1 over image
            # tokens alone) -- matches FLUX.1-dev, NOT a slice of the joint
            # (image+text) softmax used by the old sd3_instance_data.py script.
            scale = head_dim ** -0.5
            img_self_scores = torch.einsum("b h i d, b h j d -> b h i j", query, key) * scale
            img_self_attn = img_self_scores.softmax(dim=-1).mean(dim=1)  # avg heads -> [B, N_img, N_img]
            # Pool back to the pipeline's fixed 32x32 grid before leaving the GPU --
            # a no-op at 512px (N_img=1024), but at higher resolutions (e.g. 1024px,
            # N_img=4096) this keeps memory/storage identical to the 512px pipeline
            # instead of scaling quadratically with token count. See common.py.
            img_self_attn = pool_self_attn(img_self_attn)
            img_self_attn = img_self_attn.detach().half().cpu()

        encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
        encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
        encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

        encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)

        if attn.norm_added_q is not None:
            encoder_hidden_states_query_proj = attn.norm_added_q(encoder_hidden_states_query_proj)
        if attn.norm_added_k is not None:
            encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)

        joint_query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
        joint_key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
        joint_value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)

        joint_hidden_states = F.scaled_dot_product_attention(joint_query, joint_key, joint_value, dropout_p=0.0)
        joint_hidden_states = joint_hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        joint_hidden_states = joint_hidden_states.to(query.dtype)

        hidden_states, encoder_hidden_states = (
            joint_hidden_states[:, : residual.shape[1]],
            joint_hidden_states[:, residual.shape[1]:],
        )

        # Pre-output-projection vectors, used for the ConceptAttention output-space heatmap.
        # Pooled to the pipeline's fixed 32x32 grid for the same reason as img_self_attn
        # above; the heatmap dot-product is linear in these vectors, so pooling here is
        # exactly equivalent to computing the heatmap at native resolution and pooling
        # the heatmap afterward -- purely a memory optimization, not an approximation.
        image_output_vectors = pool_tokens(hidden_states).clone().cpu()
        stream_output_vectors = encoder_hidden_states.clone().cpu()

        if not attn.context_pre_only:
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states, encoder_hidden_states, stream_output_vectors, image_output_vectors, img_self_attn


class SGSJointTransformerBlock(nn.Module):
    """SD3 MMDiT block with a parallel concept<->image attention pass, adapted
    from ConceptAttention's CustomJointTransformerBlock."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
        use_dual_attention: bool = False,
    ):
        super().__init__()

        self.use_dual_attention = use_dual_attention
        self.context_pre_only = context_pre_only
        context_norm_type = "ada_norm_continous" if context_pre_only else "ada_norm_zero"

        self.norm1 = SD35AdaLayerNormZeroX(dim) if use_dual_attention else AdaLayerNormZero(dim)

        if context_norm_type == "ada_norm_continous":
            self.norm1_context = AdaLayerNormContinuous(
                dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm"
            )
        else:
            self.norm1_context = AdaLayerNormZero(dim)

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=context_pre_only,
            bias=True,
            processor=SGSJointAttnProcessor(),
            qk_norm=qk_norm,
            eps=1e-6,
        )

        if use_dual_attention:
            self.attn2 = Attention(
                query_dim=dim, cross_attention_dim=None, dim_head=attention_head_dim,
                heads=num_attention_heads, out_dim=dim, bias=True,
                processor=SGSJointAttnProcessor(), qk_norm=qk_norm, eps=1e-6,
            )
        else:
            self.attn2 = None

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        if not context_pre_only:
            self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")
        else:
            self.norm2_context = None
            self.ff_context = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        concept_hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ):
        if self.use_dual_attention:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp, norm_hidden_states2, gate_msa2 = self.norm1(
                hidden_states, emb=temb
            )
        else:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, emb=temb)

        if self.context_pre_only:
            norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states, temb)
            norm_concept_hidden_states = self.norm1_context(concept_hidden_states, temb)
        else:
            norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(
                encoder_hidden_states, emb=temb
            )
            # Concept tokens reuse the *text* stream's own AdaLN-Zero modulation
            # network (norm1_context), just like modified_double_stream_block.py
            # reuses txt_mod for FLUX.1-dev's concept tokens.
            norm_concept_hidden_states, _, _, _, _ = self.norm1_context(concept_hidden_states, emb=temb)

        # Real text<->image attention (drives the actual generation); also
        # captures the isolated image self-attention map for DETR training.
        attn_output, context_attn_output, _, image_output_vectors, img_self_attn = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            compute_img_self_attn=True,
        )
        # Concept<->image attention (analysis only; does not affect generation
        # since its output is discarded below rather than added back into `img`).
        _, concept_attn_output, concept_output_vectors, _, _ = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_concept_hidden_states,
            compute_img_self_attn=False,
        )

        concept_attention_outputs = {
            "image_output_vectors": image_output_vectors,
            "concept_output_vectors": concept_output_vectors,
            "img_self_attn": img_self_attn,
        }

        attn_output = gate_msa.unsqueeze(1) * attn_output
        hidden_states = hidden_states + attn_output

        if self.use_dual_attention:
            attn_output2 = self.attn2(hidden_states=norm_hidden_states2)
            hidden_states = hidden_states + gate_msa2.unsqueeze(1) * attn_output2

        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * self.ff(norm_hidden_states)

        if self.context_pre_only:
            encoder_hidden_states = None
        else:
            encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * context_attn_output
            norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
            encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * self.ff_context(norm_encoder_hidden_states)

            concept_hidden_states = concept_hidden_states + c_gate_msa.unsqueeze(1) * concept_attn_output
            norm_concept_hidden_states = self.norm2_context(concept_hidden_states)
            norm_concept_hidden_states = norm_concept_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
            concept_hidden_states = concept_hidden_states + c_gate_mlp.unsqueeze(1) * self.ff_context(norm_concept_hidden_states)

        return encoder_hidden_states, hidden_states, concept_hidden_states, concept_attention_outputs


class SGSSD3Transformer2DModel(ModelMixin, ConfigMixin):
    """
    Drop-in replacement for `diffusers.SD3Transformer2DModel` with concept-token
    tracking. Weight names/shapes are identical to the stock model, so
    `.from_pretrained("stabilityai/stable-diffusion-3.5-large", subfolder="transformer")`
    loads directly.
    """

    @register_to_config
    def __init__(
        self,
        sample_size: int = 128,
        patch_size: int = 2,
        in_channels: int = 16,
        num_layers: int = 38,
        attention_head_dim: int = 64,
        num_attention_heads: int = 38,
        joint_attention_dim: int = 4096,
        caption_projection_dim: int = 2432,
        pooled_projection_dim: int = 2048,
        out_channels: int = 16,
        pos_embed_max_size: int = 192,
        dual_attention_layers: tuple = (),
        qk_norm: Optional[str] = "rms_norm",
    ):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pos_embed = PatchEmbed(
            height=sample_size, width=sample_size, patch_size=patch_size,
            in_channels=in_channels, embed_dim=self.inner_dim,
            pos_embed_max_size=pos_embed_max_size,
        )
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(
            embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim
        )
        self.context_embedder = nn.Linear(joint_attention_dim, caption_projection_dim)

        self.transformer_blocks = nn.ModuleList([
            SGSJointTransformerBlock(
                dim=self.inner_dim,
                num_attention_heads=num_attention_heads,
                attention_head_dim=attention_head_dim,
                context_pre_only=i == num_layers - 1,
                qk_norm=qk_norm,
                use_dual_attention=i in dual_attention_layers,
            )
            for i in range(num_layers)
        ])

        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        concept_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.LongTensor,
        return_dict: bool = True,
    ):
        height, width = hidden_states.shape[-2:]

        hidden_states = self.pos_embed(hidden_states)
        temb = self.time_text_embed(timestep, pooled_projections)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        concept_hidden_states = self.context_embedder(concept_hidden_states)

        per_layer_image_vecs, per_layer_concept_vecs, per_layer_img_self_attn = [], [], []
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states, concept_hidden_states, layer_out = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                concept_hidden_states=concept_hidden_states,
                temb=temb,
            )
            per_layer_image_vecs.append(layer_out["image_output_vectors"])
            per_layer_concept_vecs.append(layer_out["concept_output_vectors"])
            per_layer_img_self_attn.append(layer_out["img_self_attn"])

        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        patch_size = self.config.patch_size
        height = height // patch_size
        width = width // patch_size
        hidden_states = hidden_states.reshape(
            shape=(hidden_states.shape[0], height, width, patch_size, patch_size, self.out_channels)
        )
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        output = hidden_states.reshape(
            shape=(hidden_states.shape[0], self.out_channels, height * patch_size, width * patch_size)
        )

        concept_attention_outputs = {
            "image_output_vectors": torch.stack(per_layer_image_vecs, dim=0),      # [L, B, 1024, D]
            "concept_output_vectors": torch.stack(per_layer_concept_vecs, dim=0),  # [L, B, C, D]
            "img_self_attn": torch.stack(per_layer_img_self_attn, dim=0),          # [L, B, 1024, 1024]
        }

        if not return_dict:
            return (output, concept_attention_outputs)
        return Transformer2DModelOutput(sample=output), concept_attention_outputs
