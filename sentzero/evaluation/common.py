import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def load_image(path):
    """Read an image and min-max normalize it to 8 bits (some benchmark images are 16-bit)."""
    image = np.array(Image.open(path))
    return Image.fromarray(cv2.normalize(image, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U))


class ImageDataset(Dataset):
    def __init__(self, paths, image_processor):
        self.paths = paths
        self.image_processor = image_processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.image_processor(load_image(self.paths[index]), return_tensors="pt")["pixel_values"][0]


def tokenize(prompts, tokenizer, device):
    return tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(device)


def load_prompts(prompt_file):
    """Class prompts stored as {"0": ["There is ..."], "1": [...], ...}."""
    with open(prompt_file) as f:
        prompts = json.load(f)
    return [prompts[str(i)][0] for i in range(len(prompts))]


@torch.no_grad()
def predict_images(model, image_processor, text, image_paths, output, batch_size=32, num_workers=4):
    """Run `model.predict` over a list of images against one tokenized prompt
    batch and concatenate `output` ("logits" or "attention_maps")."""
    loader = DataLoader(ImageDataset(image_paths, image_processor), batch_size=batch_size, num_workers=num_workers)
    results = []
    for pixel_values in tqdm(loader):
        pixel_values = pixel_values.to(model.device, model.dtype)
        prediction = model.predict(pixel_values, text["input_ids"], text["attention_mask"])
        results.append(prediction[output].float())
    return torch.cat(results)


def join(root, paths):
    return [os.path.join(root, p) for p in paths]
