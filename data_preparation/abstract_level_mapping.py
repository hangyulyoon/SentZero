"""Abstract-level sentence mapping (Sec. 3.1 of the paper).

An LLM maps every finding sentence to structured tuples
{"anatomy", "presence", "topic"}; the tuples are stored next to the sentences
as `mapping_phrases`, from which training builds the abstract sentences
"There [Presence] [Topic]" (see sentzero/data.py).

    # 1. query the LLM for every unique sentence (needs `pip install vllm`)
    python data_preparation/abstract_level_mapping.py generate \
        --annotations train.json validate.json --output llm_outputs.json

    # 2. parse the answers and add `mapping_phrases` to the annotation files
    python data_preparation/abstract_level_mapping.py apply \
        --annotations train.json validate.json --llm_outputs llm_outputs.json --output_dir mapped/

Answers that cannot be parsed are written to `unparsed.json` in the output
directory. Fix them by hand ({sentence: [tuple, ...]}) and pass the file back
with `--manual_fixes`; samples with unresolved sentences are otherwise kept
without tuples for those sentences.
"""

import argparse
import ast
import json
import os
import re

ANATOMIES = ["lung", "pleura", "heart", "bone", "mediastinum", "abdomen", "others"]
PRESENCES = ["yes", "no", "maybe yes"]
# anatomy names the LLM occasionally returns outside the allowed list
ANATOMY_ALIASES = {
    "breast": "others",
    "thyroid": "others",
    "diaphragm": "abdomen",
    "colon": "abdomen",
    "esophagus": "mediastinum",
    "shoulder": "bone",
}

PROMPT = (
    "I want to extract a structured Python dictionary from the following phrase: {phrase}. "
    '(1) The dictionary must contain exactly three keys — "anatomy", "presence", and "topic" — and follow this '
    'format: {{"anatomy": ..., "presence": ..., "topic": ...}}. '
    '(2) Do not leave any values blank or as "". Each dictionary value must contain only a single element. '
    '(3) The "anatomy" value must be selected from the following list: {anatomies}. Do not use values outside this '
    "list. "
    '(4) "Mediastinum" includes mediastinal structures such as the **hilum**, trachea, esophagus, thymus, pulmonary '
    "vessels (artery and vein), inferior vena cava (IVC), and aorta. "
    '(5) "Effusion" should be categorized under "pleura", except for pericardial effusion, which belongs to "heart". '
    "(6) Classify all devices or external materials (e.g., PICC, catheters, tubes, pacemakers, defibrillators, clips, "
    'and other foreign materials) as "others". Additionally, anatomical structures not included in {organs} should '
    'also be classified as "others" (e.g., breast). '
    '(7) The term "unremarkable" means that there seems no abnormality in the given anatomical structure - In such '
    'cases, just return the unremarkable + organ name as the "topic". '
    '(8) The "presence" field must be one of: "yes", "no", or "maybe yes". '
    '(9) The "topic" should represent the specific disease, device, or material mentioned in the phrase. Use concise '
    'key terms (e.g., use "effusion" instead of "right effusion"), omit unnecessary modifiers (e.g., bilateral, '
    'moderate, significant, confluent), but **do not omit any essential nouns** (e.g., use "clear lung" and "normal '
    'lung" instead of "clear" and "normal", respectively). '
    "(10) If the phrase contains multiple diseases or findings, do not omit any. In such cases, return multiple "
    "dictionaries, ensuring each dictionary still contains only one element per value. "
    "(11) Do not include any additional text before or after the output. Return only the Python dictionary. "
    "Please strictly follow conditions (1)-(11) and output only the Python dictionary without any extra comments."
)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f)


def unique_sentences(annotation_files):
    sentences = {}
    for path in annotation_files:
        for item in load_json(path):
            sentences.update(dict.fromkeys(item["key_phrases"]))
    return list(sentences)


def generate(args):
    from vllm import LLM, SamplingParams

    sentences = unique_sentences(args.annotations)
    llm = LLM(model=args.model, tensor_parallel_size=args.num_gpus, dtype="bfloat16", trust_remote_code=True)
    sampling = SamplingParams(temperature=0, max_tokens=1024)

    outputs = {}
    for start in range(0, len(sentences), args.batch_size):
        batch = sentences[start : start + args.batch_size]
        prompts = [PROMPT.format(phrase=s, anatomies=ANATOMIES, organs=ANATOMIES[:-1]) for s in batch]
        for sentence, result in zip(batch, llm.generate(prompts, sampling)):
            outputs[sentence] = result.outputs[0].text
        save_json(outputs, args.output)


def parse_answer(sentence, answer):
    """LLM answer -> list of {"anatomy", "presence", "topic"} tuples, or None."""

    def literal(text):
        try:
            return ast.literal_eval(text.strip())
        except (ValueError, SyntaxError):
            return None

    tuples = literal(answer)  # a single clean dictionary
    if isinstance(tuples, dict):
        tuples = [tuples]
    else:  # a dictionary surrounded by extra text, or several dictionaries
        match = re.search(r"\{.*\}", answer)
        tuples = literal(match.group()) if match else None
        if isinstance(tuples, dict):
            tuples = [tuples]
        else:
            tuples = [literal(m) for m in re.findall(r"\{.*?\}", answer, re.DOTALL)]
        for item in tuples:
            if isinstance(item, dict) and "may be" in sentence:
                item["presence"] = "maybe yes"

    parsed = []
    for item in tuples:
        if not isinstance(item, dict) or set(item) != {"anatomy", "presence", "topic"}:
            return None
        item["anatomy"] = ANATOMY_ALIASES.get(item["anatomy"], item["anatomy"])
        if item["anatomy"] not in ANATOMIES or item["presence"] not in PRESENCES or not item["topic"]:
            return None
        if item not in parsed:
            parsed.append(item)
    return parsed or None


def apply(args):
    mapping = {s: parse_answer(s, a) for s, a in load_json(args.llm_outputs).items()}
    if args.manual_fixes:
        mapping.update(load_json(args.manual_fixes))
    unparsed = sorted(s for s, tuples in mapping.items() if tuples is None)

    os.makedirs(args.output_dir, exist_ok=True)
    save_json(unparsed, os.path.join(args.output_dir, "unparsed.json"))
    print(f"{len(mapping) - len(unparsed)} sentences mapped, {len(unparsed)} unparsed")

    for path in args.annotations:
        annotations = load_json(path)
        for item in annotations:
            item["mapping_phrases"] = [mapping.get(s) or [] for s in item["key_phrases"]]
        save_json(annotations, os.path.join(args.output_dir, os.path.basename(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("generate", help="query the LLM for every unique sentence")
    p.add_argument("--annotations", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-Next-80B-A3B-Instruct")
    p.add_argument("--num_gpus", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=512)
    p.set_defaults(run=generate)

    p = commands.add_parser("apply", help="parse the LLM answers into the annotation files")
    p.add_argument("--annotations", nargs="+", required=True)
    p.add_argument("--llm_outputs", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--manual_fixes", default=None)
    p.set_defaults(run=apply)

    args = parser.parse_args()
    args.run(args)
