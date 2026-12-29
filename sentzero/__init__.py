from transformers import AutoImageProcessor, AutoTokenizer

from .configuration import SentZeroConfig
from .modeling import SentZeroModel

__all__ = ["SentZeroConfig", "SentZeroModel", "load_pretrained", "load_processors"]


def load_processors(tokenizer_name, image_processor_name, image_size=None):
    """Tokenizer and image processor (shortest-edge resize + center crop to `image_size`)."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    image_processor = AutoImageProcessor.from_pretrained(image_processor_name, use_fast=False)
    if image_size:
        image_processor.size = {"shortest_edge": image_size}
        image_processor.crop_size = {"height": image_size, "width": image_size}
    return tokenizer, image_processor


def load_pretrained(name_or_path="hangyulmd/SentZero", **kwargs):
    """Load a trained SentZero model with its tokenizer and image processor
    from the Hugging Face Hub or a local directory."""
    model = SentZeroModel.from_pretrained(name_or_path, **kwargs)
    tokenizer, image_processor = load_processors(name_or_path, name_or_path)
    return model, tokenizer, image_processor
