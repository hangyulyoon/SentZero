"""Zero-shot classification and grounding of a single chest X-ray.

    python demo.py --image cxr.jpg --prompts "There is pneumothorax" "There is pleural effusion"

Prints the probability of each prompt and saves its attention map overlaid on
the image to `--output_dir`.
"""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sentzero import load_pretrained


def overlay(image, attention_map, alpha=0.45):
    """Blend an (h, w) attention map over the central square of the image
    (the region the image processor keeps)."""
    image = np.array(image.convert("RGB"))
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2

    heat = F.interpolate(attention_map[None, None], size=(side, side), mode="bilinear", align_corners=False)[0, 0]
    heat = ((heat - heat.min()) / (heat.max() - heat.min() + 1e-8)).cpu().numpy()
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

    crop = image[top : top + side, left : left + side]
    image[top : top + side, left : left + side] = cv2.addWeighted(crop, 1 - alpha, heat, alpha, 0)
    return Image.fromarray(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompts", nargs="+", required=True)
    parser.add_argument("--checkpoint", default="hangyulmd/SentZero")
    parser.add_argument("--output_dir", default="demo_outputs")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, image_processor = load_pretrained(args.checkpoint)
    model.to(device)

    image = Image.open(args.image)
    pixel_values = image_processor(image, return_tensors="pt")["pixel_values"].to(device)
    text = tokenizer(args.prompts, padding=True, return_tensors="pt").to(device)
    outputs = model.predict(pixel_values, text["input_ids"], text["attention_mask"])

    os.makedirs(args.output_dir, exist_ok=True)
    probabilities = outputs["logits"][0].sigmoid()
    for i, prompt in enumerate(args.prompts):
        path = os.path.join(args.output_dir, f"attention_{i}.png")
        overlay(image, outputs["attention_maps"][0, i]).save(path)
        print(f"{probabilities[i].item():.3f}  {prompt}  ->  {path}")


if __name__ == "__main__":
    main()
