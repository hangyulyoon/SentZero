import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModel, Dinov2Config, Dinov2Model, MPNetConfig, MPNetModel, PreTrainedModel
from transformers.models.dinov2.modeling_dinov2 import Dinov2Encoder

from .configuration import SentZeroConfig
from .losses import (
    FN_STRATEGIES,
    false_negative_mask,
    gather,
    image_index_offset,
    multi_positive_nce,
    patch_attraction_loss,
)

# sentences are padded to this many tokens before they are compared across
# processes to find false negatives
MAX_SENTENCE_TOKENS = 128


class ModulationUnit(nn.Module):
    """Standardize -> FiLM (scale / shift predicted from the condition) -> two linear layers."""

    def __init__(self, dim):
        super().__init__()
        self.film = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, 2 * dim))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Linear(dim, dim))
        # start from the identity modulation (scale 1, shift 0)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x, condition):
        scale, shift = self.film(condition).chunk(2, dim=-1)
        x = F.layer_norm(x, x.shape[-1:]) * (1 + scale) + shift
        return self.proj(x)


class SentenceConditionedModulation(nn.Module):
    """Residual refinement of the attention-pooled visual feature, conditioned
    on the sentence embedding (Sec. 3.3)."""

    def __init__(self, dim, num_units=2):
        super().__init__()
        self.units = nn.ModuleList(ModulationUnit(dim) for _ in range(num_units))
        self.norm = nn.LayerNorm(dim)

    def forward(self, pooled, sentence):
        condition = torch.cat([sentence, pooled], dim=-1)
        x = pooled
        for unit in self.units:
            x = unit(x, condition)
        return self.norm(pooled + x)


class SentZeroModel(PreTrainedModel):
    """SentZero: sentence-centric vision-language model for chest X-rays.

    A LoRA-tuned ViT backbone with multi-layer feature aggregation and a few
    trainable transformer blocks produces patch embeddings; a text encoder
    produces one embedding per sentence. Each sentence attends over the patches
    by cosine similarity, and the pooled visual feature is modulated by the
    sentence before the two are compared.

    The pretrained vision backbone stays frozen (only its LoRA adapters are
    trained), so checkpoints do not store it: `save_pretrained` writes the
    weights trained by SentZero and `from_pretrained` fetches the backbone from
    its original repository. For a new training run, pass
    `pretrained_vision=True, pretrained_text=True` to the constructor.
    """

    config_class = SentZeroConfig

    def __init__(self, config: SentZeroConfig, pretrained_vision: bool = False, pretrained_text: bool = False):
        super().__init__(config)
        if config.fn_strategy not in FN_STRATEGIES:
            raise ValueError(f"fn_strategy must be one of {FN_STRATEGIES}")

        if pretrained_vision:
            vision_model = AutoModel.from_pretrained(config.vision_model_name)
        else:
            vision_model = Dinov2Model(Dinov2Config(**config.vision_config))
        if pretrained_text:
            self.text_model = AutoModel.from_pretrained(config.text_model_name)
        else:
            self.text_model = MPNetModel(MPNetConfig(**config.text_config))
        dim = vision_model.config.hidden_size

        if config.lora_r > 0:
            linear_layers = [n for n, m in vision_model.named_modules() if isinstance(m, nn.Linear)]
            lora = LoraConfig(r=config.lora_r, lora_alpha=config.lora_alpha, target_modules=linear_layers, bias="none")
            vision_model = get_peft_model(vision_model, lora)  # freezes the base weights
            vision_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            vision_model.enable_input_require_grads()
        else:
            vision_model.requires_grad_(False)
        self.vision_model = vision_model

        # multi-layer feature aggregation: one MLP + LayerNorm per selected layer
        self.fusion_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in config.fusion_layers
        )
        self.fusion_norms = nn.ModuleList(nn.LayerNorm(dim) for _ in config.fusion_layers)

        self.align_transformer = Dinov2Encoder(
            Dinov2Config(hidden_size=dim, num_hidden_layers=config.num_align_layers, attn_implementation="sdpa")
        )
        self.vision_norm = nn.LayerNorm(dim)
        self.text_norm = nn.LayerNorm(dim)
        self.modulation = SentenceConditionedModulation(dim) if config.use_modulation else None
        self.register_buffer("log_temperature", torch.tensor([math.log(config.softmax_temperature)]))

    @property
    def temperature(self):
        return self.log_temperature.exp()

    # --------------------------------------------------------------- checkpoints
    @staticmethod
    def is_frozen_backbone_weight(name):
        return name.startswith("vision_model.") and "lora_" not in name

    def save_pretrained(self, save_directory, **kwargs):
        """Save the config and every weight except the frozen vision backbone."""
        state_dict = kwargs.pop("state_dict", None) or self.state_dict()
        state_dict = {k: v for k, v in state_dict.items() if not self.is_frozen_backbone_weight(k)}
        super().save_pretrained(save_directory, state_dict=state_dict, **kwargs)

    @classmethod
    def from_pretrained(cls, name_or_path, **kwargs):
        """Load a SentZero checkpoint from a local directory or the Hugging Face
        Hub, on top of the frozen vision backbone (`config.vision_model_name`)."""
        config = SentZeroConfig.from_pretrained(name_or_path, **kwargs)
        model = cls(config, pretrained_vision=True)
        if config.backbone_dtype:  # use the backbone exactly as the model was trained with it
            dtype = getattr(torch, config.backbone_dtype)
            for name, param in model.named_parameters():
                if cls.is_frozen_backbone_weight(name):
                    param.data = param.data.to(dtype).to(param.dtype)
        if os.path.isdir(name_or_path):
            weights = os.path.join(name_or_path, "model.safetensors")
        else:
            weights = hf_hub_download(name_or_path, "model.safetensors", **kwargs)
        missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
        missing = [k for k in missing if not cls.is_frozen_backbone_weight(k)]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
        return model.eval()

    # ------------------------------------------------------------------ encoders
    def encode_image(self, pixel_values):
        """(B, 1 + L, D): [CLS] and patch embeddings."""
        fusion_layers = self.config.fusion_layers
        with torch.set_grad_enabled(self.config.lora_r > 0 and torch.is_grad_enabled()):
            output = self.vision_model(pixel_values, output_hidden_states=bool(fusion_layers))
        tokens = output.last_hidden_state
        cls_token, patches = tokens[:, :1], tokens[:, 1:]
        if fusion_layers:
            fused = [
                norm(mlp(output.hidden_states[layer][:, 1:]))
                for layer, mlp, norm in zip(fusion_layers, self.fusion_mlps, self.fusion_norms)
            ]
            patches = patches + sum(fused) / len(fused)
        tokens = self.align_transformer(torch.cat([cls_token, patches], dim=1))[0]
        return self.vision_norm(tokens)

    def encode_text(self, input_ids, attention_mask):
        """(N, D): mean-pooled sentence embeddings."""
        tokens = self.text_model(input_ids=input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.text_norm(pooled.to(tokens.dtype))

    # ----------------------------------------------------------------- alignment
    def align(self, text_embeds, image_embeds):
        """Score every sentence against every image.

        Returns
            similarity (N, B): cosine between each sentence and its
                sentence-conditioned visual feature
            attention (B, N, L): softmax attention of each sentence over the patches
            patch_similarity (B, N, L): raw sentence-to-patch cosines
        """
        patches = image_embeds[:, 1:]
        sentences = text_embeds.unsqueeze(0).expand(patches.size(0), -1, -1)
        sentences_unit = F.normalize(sentences, dim=-1)

        patch_similarity = torch.bmm(sentences_unit, F.normalize(patches, dim=-1).transpose(1, 2))
        attention = F.softmax(patch_similarity / self.temperature, dim=-1)
        pooled = torch.bmm(attention, patches)
        if self.modulation is not None:
            pooled = self.modulation(pooled, sentences)

        similarity = (sentences_unit * F.normalize(pooled, dim=-1)).sum(-1)
        return similarity.T, attention, patch_similarity

    # ------------------------------------------------------------------ training
    def forward(self, pixel_values, input_ids, attention_mask, sentence_owner, return_loss=True):
        """Training step.

        input_ids / attention_mask: (N, T) all sentences of the batch
        sentence_owner: (N,) index of the image each sentence belongs to
        """
        image_embeds = self.encode_image(pixel_values)
        text_embeds = self.encode_text(input_ids, attention_mask)

        # the loss is computed over the images and sentences of all processes
        owner = sentence_owner + image_index_offset(pixel_values.size(0), pixel_values.device)
        pad = MAX_SENTENCE_TOKENS - input_ids.size(1)
        input_ids = F.pad(input_ids, (0, pad), value=self.text_model.config.pad_token_id)
        image_embeds, text_embeds = gather(image_embeds), gather(text_embeds)
        owner, input_ids = gather(owner), gather(input_ids)

        similarity, _, patch_similarity = self.align(text_embeds, image_embeds)

        strategy = self.config.fn_strategy
        fn_mask = None
        if strategy != "none":
            fn_mask = false_negative_mask(input_ids, owner, image_embeds.size(0))

        contrastive_loss = multi_positive_nce(
            similarity,
            owner,
            self.temperature,
            fn_mask=fn_mask if strategy in ("masking", "transition") else None,
            fn_as_positive=strategy == "transition",
        )
        fn_loss = similarity.new_zeros((), dtype=torch.float32)
        if strategy == "attraction":
            fn_loss = patch_attraction_loss(patch_similarity, fn_mask, self.config.fn_patch_ratio)

        loss = contrastive_loss + self.config.fn_loss_weight * fn_loss
        return {"loss": loss, "contrastive_loss": contrastive_loss.detach(), "fn_loss": fn_loss.detach()}

    # ----------------------------------------------------------------- inference
    @torch.no_grad()
    def predict(self, pixel_values, input_ids, attention_mask):
        """Zero-shot inference of B images against N text prompts.

        Returns
            logits (B, N): sigmoid(logits) is the probability of each prompt
            attention_maps (B, N, H, W): attention of each prompt over the
                patch grid, used for grounding
        """
        image_embeds = self.encode_image(pixel_values)
        text_embeds = self.encode_text(input_ids, attention_mask)
        similarity, attention, _ = self.align(text_embeds, image_embeds)
        side = int(math.sqrt(attention.size(-1)))
        return {
            "logits": similarity.T / self.temperature,
            "attention_maps": attention.reshape(*attention.shape[:2], side, side),
        }
