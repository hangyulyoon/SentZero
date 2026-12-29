"""Zero-shot grounding (pointing game accuracy): the peak of the attention map
of a text prompt must fall inside a ground-truth box of the finding."""

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from .common import join, load_prompts, predict_images, tokenize

# prompt name -> class name used in the ChestXDet10 annotations
CHESTXDET10_CLASSES = {
    "Atelectasis": "Atelectasis",
    "Tissue Calcification": "Calcification",
    "Pulmonary Consolidation": "Consolidation",
    "Pleural Effusion": "Effusion",
    "Pulmonary Emphysema": "Emphysema",
    "Fibrosis": "Fibrosis",
    "Bone Fracture": "Fracture",
    "Pulmonary Mass": "Mass",
    "Lung Nodule": "Nodule",
    "Pneumothorax": "Pneumothorax",
}


def attention_peak(attention_map, image_size):
    """(x, y) of the attention peak in original image coordinates.

    The image processor resizes the shortest edge and center-crops a square, so
    the (h, w) patch map is upsampled onto the central square of the image.
    """
    height, width = image_size
    side = min(height, width)
    upsampled = F.interpolate(attention_map[None, None], size=(side, side), mode="bilinear", align_corners=False)
    y, x = np.unravel_index(upsampled.argmax().item(), (side, side))
    return x + (width - side) // 2, y + (height - side) // 2


def point_in_boxes(point, boxes):
    x, y = point
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes)


def evaluate_chestxdet10(model, tokenizer, image_processor, data_root, **loader_kwargs):
    """Pointing accuracy per class and its mean over the 10 classes."""
    image_paths = pd.read_csv(os.path.join(data_root, "ChestXDet10/chestXDet10_test_image.csv"))["Path"].tolist()
    prompts = load_prompts(os.path.join(data_root, "ChestXDet10/chestXDet10_test_text.json"))
    class_index = {CHESTXDET10_CLASSES[p.replace("There is ", "")]: i for i, p in enumerate(prompts)}
    with open(os.path.join(data_root, "ChestXDet10/test.json")) as f:
        annotations = {item["file_name"]: item for item in json.load(f)}

    text = tokenize(prompts, tokenizer, model.device)
    attention_maps = predict_images(
        model, image_processor, text, join(data_root, image_paths), "attention_maps", **loader_kwargs
    )

    hits = defaultdict(list)
    for path, maps in zip(tqdm(image_paths), attention_maps):
        annotation = annotations[os.path.basename(path)]
        width, height = Image.open(os.path.join(data_root, path)).size
        boxes = defaultdict(list)
        for cls, box in zip(annotation["syms"], annotation["boxes"]):
            boxes[cls].append(box)
        for cls, cls_boxes in boxes.items():
            if cls in class_index:  # annotations outside the 10 evaluated classes are skipped
                point = attention_peak(maps[class_index[cls]], (height, width))
                hits[cls].append(point_in_boxes(point, cls_boxes))

    results = {cls: float(np.mean(h)) for cls, h in hits.items()}
    results["mean"] = float(np.mean(list(results.values())))
    return results


@torch.no_grad()
def evaluate_mscxr(model, tokenizer, image_processor, data_root, image_dir):
    """Pointing accuracy over the phrase-box pairs of the MS-CXR test split."""
    with open(os.path.join(data_root, "MS-CXR/test.json")) as f:
        samples = json.load(f)

    hits = []
    for sample in tqdm(samples):
        image = Image.open(os.path.join(image_dir, sample["image"]))
        phrase, boxes = sample["det"][0]["name"], sample["det"][0]["label"]
        pixel_values = image_processor(image, return_tensors="pt")["pixel_values"].to(model.device, model.dtype)
        text = tokenize(phrase, tokenizer, model.device)
        attention_map = model.predict(pixel_values, text["input_ids"], text["attention_mask"])["attention_maps"][0, 0]
        hits.append(point_in_boxes(attention_peak(attention_map.float(), image.size[::-1]), boxes[:1]))
    return float(np.mean(hits))


def evaluate_grounding(model, tokenizer, image_processor, data_root, image_dir, benchmarks, **loader_kwargs):
    results = {}
    if "ChestXDet10" in benchmarks:
        results["ChestXDet10"] = evaluate_chestxdet10(model, tokenizer, image_processor, data_root, **loader_kwargs)
        print(f"ChestXDet10: pointing accuracy {results['ChestXDet10']['mean']:.4f}")
    if "MS-CXR" in benchmarks:
        results["MS-CXR"] = evaluate_mscxr(model, tokenizer, image_processor, data_root, image_dir)
        print(f"MS-CXR: pointing accuracy {results['MS-CXR']:.4f}")
    return results
