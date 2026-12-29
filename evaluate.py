"""Zero-shot evaluation of SentZero: multi-label classification (AUROC) and
grounding (pointing game accuracy).

    python evaluate.py --data_root /path/to/cxr_datasets
    python evaluate.py --data_root /path/to/cxr_datasets --checkpoint outputs/sentzero/best
"""

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

from sentzero import load_pretrained
from sentzero.evaluation import evaluate_classification, evaluate_grounding


def main():
    defaults = OmegaConf.load(os.path.join(os.path.dirname(__file__), "configs", "sentzero.yaml"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="hangyulmd/SentZero", help="Hugging Face repo or local directory")
    parser.add_argument("--data_root", required=True, help="directory holding the benchmark datasets")
    parser.add_argument("--classification", nargs="*", default=list(defaults.eval.classification))
    parser.add_argument("--grounding", nargs="*", default=list(defaults.eval.grounding))
    parser.add_argument("--batch_size", type=int, default=defaults.eval.batch_size)
    parser.add_argument("--num_workers", type=int, default=defaults.eval.num_workers)
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, image_processor = load_pretrained(args.checkpoint)
    model.to(device)

    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers}
    results = {
        "classification (AUROC)": evaluate_classification(
            model, tokenizer, image_processor, args.data_root, args.classification, **loader_kwargs
        ),
        "grounding (pointing accuracy)": evaluate_grounding(
            model,
            tokenizer,
            image_processor,
            args.data_root,
            os.path.join(args.data_root, defaults.data.image_dir),
            args.grounding,
            **loader_kwargs,
        ),
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
