"""Pretrain SentZero on MIMIC-CXR image-sentence pairs.

    torchrun --nproc_per_node=4 train.py data.root=/path/to/cxr_datasets

The best checkpoint (lowest validation loss) is saved to `<output_dir>/best`
and can be passed to evaluate.py.
"""

import os
import sys
from collections import defaultdict

import torch
from omegaconf import OmegaConf
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

from sentzero import SentZeroConfig, SentZeroModel, load_processors
from sentzero.data import Collator, SentenceDataset


class SentZeroTrainer(Trainer):
    """`Trainer` that also logs the individual loss terms."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_terms = defaultdict(list)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        if model.training:
            for name in ("contrastive_loss", "fn_loss"):
                self.loss_terms[name].append(outputs[name].float().mean().item())
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:
            logs.update({name: sum(values) / len(values) for name, values in self.loss_terms.items() if values})
            self.loss_terms.clear()
        super().log(logs, *args, **kwargs)


def main():
    cfg = OmegaConf.merge(
        OmegaConf.load(os.path.join(os.path.dirname(__file__), "configs", "sentzero.yaml")),
        OmegaConf.from_cli(sys.argv[1:]),
    )
    cfg = OmegaConf.to_container(cfg, resolve=True)
    set_seed(cfg["seed"])

    model_cfg = dict(cfg["model"], backbone_dtype="bfloat16" if cfg["train"].get("bf16") else None)
    config = SentZeroConfig.from_backbones(
        model_cfg.pop("vision_model_name"), model_cfg.pop("text_model_name"), **model_cfg
    )
    model = SentZeroModel(config, pretrained_vision=True, pretrained_text=True)
    if cfg["train"].get("bf16"):
        model.to(torch.bfloat16)
    tokenizer, image_processor = load_processors(config.text_model_name, config.vision_model_name, config.image_size)

    data = cfg["data"]
    root = data["root"]
    image_dir = os.path.join(root, data["image_dir"])
    train_dataset = SentenceDataset(
        os.path.join(root, data["train_file"]),
        image_dir,
        add_mapping=data["add_mapping"],
        exclude_file=os.path.join(root, data["exclude_file"]) if data.get("exclude_file") else None,
    )
    eval_dataset = SentenceDataset(os.path.join(root, data["val_file"]), image_dir, add_mapping=data["add_mapping"])

    train_args = dict(cfg["train"])
    if "eval_strategy" not in TrainingArguments.__dataclass_fields__:  # transformers < 4.41
        train_args["evaluation_strategy"] = train_args.pop("eval_strategy")
    args = TrainingArguments(**train_args, deepspeed=cfg.get("deepspeed"), seed=cfg["seed"], label_names=[])

    trainer = SentZeroTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=Collator(tokenizer, image_processor),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg["early_stopping_patience"])],
    )
    trainer.train()

    if trainer.is_world_process_zero():
        best_dir = os.path.join(args.output_dir, "best")
        trainer.model.to(torch.float32).save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        image_processor.save_pretrained(best_dir)
        OmegaConf.save(cfg, os.path.join(best_dir, "training_config.yaml"))
        print(f"best checkpoint ({trainer.state.best_model_checkpoint}) saved to {best_dir}")


if __name__ == "__main__":
    main()
