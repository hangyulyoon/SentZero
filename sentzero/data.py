"""MIMIC-CXR image-sentence pairs for pretraining.

Each entry of the annotation JSON describes one image:

    {
      "dicom_id": "p10/p10000032/s50414267/02aa804e-....jpg",
      "key_phrases": ["There is mild opacity in the bilateral lung base", ...],
      "mapping_phrases": [[{"anatomy": "lung", "presence": "yes", "topic": "opacity"}], ...]
    }

`key_phrases` are the finding sentences extracted from the report and
`mapping_phrases[i]` holds the structured tuples of `key_phrases[i]`
(see data_preparation/). Abstract-level sentence mapping turns every tuple
into a concise sentence that is added as one more positive of the image.
"""

import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from .modeling import MAX_SENTENCE_TOKENS

PRESENCE_TEMPLATES = {
    "yes": "There is {}",
    "maybe yes": "There may be {}",
    "no": "There is no {}",
    "maybe no": "There may be no {}",
}


def abstract_sentence(finding: dict) -> str:
    """(Topic, Presence) -> 'There [Presence] [Topic]'."""
    return PRESENCE_TEMPLATES[finding["presence"]].format(finding["topic"])


class SentenceDataset(Dataset):
    def __init__(self, annotation_file, image_dir, add_mapping=True, exclude_file=None):
        with open(annotation_file) as f:
            annotations = json.load(f)

        excluded = set()
        if exclude_file:  # e.g. the MS-CXR test images, which come from MIMIC-CXR
            with open(exclude_file) as f:
                excluded = {os.path.basename(item["image"]) for item in json.load(f)}

        self.samples = []
        for item in annotations:
            sentences = [s for s in item.get("key_phrases") or [] if s.strip()]
            if not sentences or not item.get("mapping_phrases"):
                continue
            if os.path.basename(item["dicom_id"]) in excluded:
                continue
            if add_mapping:
                abstract = [abstract_sentence(f) for findings in item["mapping_phrases"] for f in findings]
                sentences = list(dict.fromkeys(sentences + abstract))  # unique, order kept
            self.samples.append((os.path.join(image_dir, item["dicom_id"]), sentences))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, sentences = self.samples[index]
        return {"image": Image.open(path).convert("RGB"), "sentences": sentences}


class Collator:
    """Batches images and flattens the sentences of all images into one
    tokenized batch; `sentence_owner` maps each sentence back to its image."""

    def __init__(self, tokenizer, image_processor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    def __call__(self, batch):
        sentences = [s for item in batch for s in item["sentences"]]
        owner = [i for i, item in enumerate(batch) for _ in item["sentences"]]
        text = self.tokenizer(
            sentences, padding=True, truncation=True, max_length=MAX_SENTENCE_TOKENS, return_tensors="pt"
        )
        images = self.image_processor([item["image"] for item in batch], return_tensors="pt")
        return {
            "pixel_values": images["pixel_values"],
            "input_ids": text["input_ids"],
            "attention_mask": text["attention_mask"],
            "sentence_owner": torch.tensor(owner),
        }
