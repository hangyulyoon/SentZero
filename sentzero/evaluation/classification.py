"""Zero-shot multi-label classification (macro AUROC).

The benchmark files (image lists, class prompts and labels) follow the layout
released by CARZero (https://github.com/laihaoran/CARZero), and the label
construction below is ported from its evaluation code.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import join, load_prompts, predict_images, tokenize

# image list (csv with a `Path` column), class prompts and labels, relative to the data root
BENCHMARKS = {
    "OpenI": ("OpenI/openi_multi_label_image.csv", "OpenI/openi_multi_label_text.json", "OpenI/custom.csv"),
    "ChestXray14": (
        "ChestXray14/chestxray14_test_image.csv",
        "ChestXray14/chestxray14_test_text.json",
        "ChestXray14/test_list.txt",
    ),
    "PadChest": (
        "PadChest/padchest_multi_label_image.csv",
        "PadChest/padchest_multi_label_text.json",
        "PadChest/manual_image.json",
    ),
    "ChestXDet10": (
        "ChestXDet10/chestXDet10_test_image.csv",
        "ChestXDet10/chestXDet10_test_text.json",
        "ChestXDet10/test.json",
    ),
    "CheXpert": ("Chexpert/chexpert5_test_image.csv", "Chexpert/chexpert5_test_text.json", "Chexpert/test_labels.csv"),
}

OPENI_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia", "Fracture", "Opacity", "Lesion",
    "Calcified Granuloma", "Granuloma",
]  # fmt: skip
OPENI_SYNONYMS = {
    "Pleural_Thickening": "pleural thickening",
    "Infiltration": "infiltrate",
    "Atelectasis": "atelectases",
}
CHESTXRAY14_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Lung Mass", "Lung Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia",
]  # fmt: skip
CHEXPERT_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
CHESTXDET10_CLASSES = [
    "Atelectasis", "Calcification", "Consolidation", "Effusion", "Emphysema", "Fibrosis", "Fracture", "Mass",
    "Nodule", "Pneumothorax",
]  # fmt: skip


def load_labels(name, label_file, image_paths):
    """(num_images, num_classes) binary labels, columns in prompt order."""
    if name == "OpenI":
        text = pd.read_csv(label_file)["labels_automatic"].replace(np.nan, "-1")
        columns = []
        for cls in OPENI_CLASSES:
            mask = text.str.contains(cls.lower())
            if cls in OPENI_SYNONYMS:
                mask |= text.str.contains(OPENI_SYNONYMS[cls])
            columns.append(mask.values)
        return np.stack(columns, axis=1).astype(np.float32)

    if name == "ChestXray14":
        table = pd.read_csv(label_file, sep=" ", names=["path"] + CHESTXRAY14_CLASSES)
        return table[CHESTXRAY14_CLASSES].values

    if name == "CheXpert":
        return pd.read_csv(label_file)[CHEXPERT_CLASSES].values

    if name == "PadChest":
        with open(label_file) as f:
            image_labels = list(json.load(f).values())
        classes = sorted({label for labels in image_labels for label in labels} - {"normal"})
        return np.array([[cls in labels for cls in classes] for labels in image_labels], dtype=np.int64)

    if name == "ChestXDet10":
        with open(label_file) as f:
            findings = {item["file_name"]: item["syms"] for item in json.load(f)}
        return np.array(
            [[cls in findings[os.path.basename(p)] for cls in CHESTXDET10_CLASSES] for p in image_paths],
            dtype=np.int64,
        )

    raise ValueError(f"unknown classification benchmark: {name}")


def evaluate_classification(model, tokenizer, image_processor, data_root, benchmarks, **loader_kwargs):
    """Macro AUROC of each benchmark in `benchmarks`."""
    results = {}
    for name in benchmarks:
        image_file, prompt_file, label_file = join(data_root, BENCHMARKS[name])
        image_paths = pd.read_csv(image_file)["Path"].tolist()
        text = tokenize(load_prompts(prompt_file), tokenizer, model.device)
        logits = predict_images(model, image_processor, text, join(data_root, image_paths), "logits", **loader_kwargs)
        labels = load_labels(name, label_file, image_paths)
        results[name] = roc_auc_score(labels, logits.cpu().numpy(), average="macro")
        print(f"{name}: AUROC {results[name]:.4f}")
    return results
