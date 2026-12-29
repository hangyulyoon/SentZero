from transformers import AutoConfig, PretrainedConfig


class SentZeroConfig(PretrainedConfig):
    """Configuration of `SentZeroModel`.

    `vision_config` / `text_config` hold the backbone architectures as plain
    dicts, so a released checkpoint is self-contained and can be loaded without
    fetching the backbones. Use `SentZeroConfig.from_backbones` to create a
    config for a new training run.

    The four components ablated in the paper map to:
        multi-layer feature aggregation   -> `fusion_layers` ([] disables it)
        sentence-conditioned modulation   -> `use_modulation`
        false-negative mitigation         -> `fn_strategy`, `fn_loss_weight`, `fn_patch_ratio`
        abstract-level sentence mapping   -> a data option (`data.add_mapping`)
    """

    model_type = "sentzero"

    def __init__(
        self,
        vision_config: dict = None,
        text_config: dict = None,
        vision_model_name: str = "microsoft/rad-dino-maira-2",
        text_model_name: str = "sentence-transformers/all-mpnet-base-v2",
        image_size: int = 518,
        lora_r: int = 16,
        lora_alpha: int = 48,
        fusion_layers: list = (3, 6, 9),
        num_align_layers: int = 4,
        use_modulation: bool = True,
        softmax_temperature: float = 0.1,
        fn_strategy: str = "attraction",
        fn_loss_weight: float = 0.01,
        fn_patch_ratio: float = 0.2,
        backbone_dtype: str = "bfloat16",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vision_config = vision_config or {}
        self.text_config = text_config or {}
        self.vision_model_name = vision_model_name
        self.text_model_name = text_model_name
        self.image_size = image_size
        # LoRA on every linear layer of the vision backbone (0 = frozen backbone)
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        # backbone layers whose patch tokens are fused into the final ones
        self.fusion_layers = list(fusion_layers)
        # trainable transformer blocks on top of the vision backbone
        self.num_align_layers = num_align_layers
        self.use_modulation = use_modulation
        # shared by the patch attention (tau_a) and the logits (tau_l)
        self.softmax_temperature = softmax_temperature
        # attraction (ours) | masking | transition | none
        self.fn_strategy = fn_strategy
        self.fn_loss_weight = fn_loss_weight
        self.fn_patch_ratio = fn_patch_ratio
        # precision the frozen vision backbone was held in during training
        # (None = float32); `from_pretrained` rounds the backbone to match
        self.backbone_dtype = backbone_dtype

    @classmethod
    def from_backbones(cls, vision_model_name, text_model_name, **kwargs):
        """Read the backbone architectures from their pretrained checkpoints."""
        return cls(
            vision_config=AutoConfig.from_pretrained(vision_model_name).to_diff_dict(),
            text_config=AutoConfig.from_pretrained(text_model_name).to_diff_dict(),
            vision_model_name=vision_model_name,
            text_model_name=text_model_name,
            **kwargs,
        )
