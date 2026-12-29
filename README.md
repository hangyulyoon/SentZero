<div align="center">

# [ICLR 2027] SentZero - An Enhanced Sentence-Centric Vision-Language Pretraining for Multi-Task Zero-Shot Chest X-Ray Analysis 

[Hangyul Yoon](https://www.linkedin.com/in/hangyul-yoon-a10838203/)<sup>1</sup>, [Hyungyung Lee](https://ttumyche.github.io/)<sup>2</sup>, [Edward Choi](https://mp2893.com/index.html)<sup>1</sup>, [Eunho Yang](https://mli.kaist.ac.kr/)<sup>1</sup>

<sup>1</sup> Korea Advanced Institute of Science & Technology (KAIST), South Korea<br>
<sup>2</sup> Agency for Science, Technology and Research (A*STAR), Singapore

[![arXiv](https://img.shields.io/badge/arXiv-2609.34479-red?logo=arxiv)](https://arxiv.org/abs/2609.34479)  [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Model-SentZero-ffc107?color=ffc107&logoColor=white)](https://huggingface.co/hangyulmd/SentZero)

</div>

SentZero is a vision-language model for chest X-rays that is pretrained on image–sentence pairs and used **zero-shot**: one model, queried with plain text prompts such as *"There is pneumothorax"*, performs multi-label classification and grounding without any task-specific fine-tuning.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="Overview of the SentZero training framework" />
</p>

Radiology reports describe a narrow set of findings, so the same clinical statement recurs across many patients. SentZero turns this redundancy into supervision with three components:

- **Abstract-level sentence mapping.** An LLM maps each finding sentence to a (topic, presence) tuple, which yields a concise extra positive sentence: *"There is mild opacity in the bilateral lung base"* → *"There is opacity"*.
- **False-negative mitigation.** A sentence that also appears in another image's report is a false negative for that image. Instead of masking or relabeling the pair, an auxiliary loss attracts only the top-M% most similar patches of the image toward the sentence, leaving the contrastive objective intact.
- **Sentence-conditioned residual modulation.** The attention-pooled visual feature is refined by FiLM layers conditioned on the sentence embedding before the two are compared.

## Results

Zero-shot results of the released checkpoint, reproduced with `evaluate.py` in this repository.

| | OpenI | ChestXray14 | PadChest | CXD10<br>(classification) | CheXpert | CXD10<br>(grounding) | MS-CXR |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| CARZero (CVPR'24) | 0.838 | 0.811 | 0.810 | 0.796 | **0.923** | 0.543 | 0.749 |
| RadZero (NeurIPS'25) | 0.847 | 0.804 | 0.841 | 0.787 | 0.900 | 0.622 | 0.844 |
| CoNNs (MICCAI'26) | 0.871 | 0.819 | 0.835 | 0.825 | 0.920 | 0.656 | 0.872 |
| GLINT (arXiv'26) | 0.871 | 0.817 | 0.853 | 0.812 | 0.918 | 0.625 | 0.886 |
| **SentZero** | **0.889** | **0.839** | **0.861** | **0.843** | 0.904 | **0.732** | **0.922** |

<p align="center">
  <img src="assets/attention_example_1.png" width="45%" alt="Attention map example" />
  <img src="assets/attention_example_2.png" width="45%" alt="Attention map example" />
</p>
<p align="center"><em>Attention maps of text prompts on ChestXDet10 (green: ground-truth boxes).</em></p>

## Installation

```bash
git clone https://github.com/hangyulyoon/SentZero.git
cd SentZero
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.2 and Transformers 4.39.

## Quick start

The checkpoint is downloaded from [hangyulmd/SentZero](https://huggingface.co/hangyulmd/SentZero) on first use.

```python
import torch
from PIL import Image
from sentzero import load_pretrained

model, tokenizer, image_processor = load_pretrained("hangyulmd/SentZero")

image = Image.open("cxr.jpg")
prompts = ["There is pneumothorax", "There is pleural effusion"]

pixel_values = image_processor(image, return_tensors="pt")["pixel_values"]
text = tokenizer(prompts, padding=True, return_tensors="pt")
outputs = model.predict(pixel_values, text["input_ids"], text["attention_mask"])

probabilities = outputs["logits"].sigmoid()   # (1, 2) probability of each prompt
attention_maps = outputs["attention_maps"]    # (1, 2, 37, 37) where each prompt is found
```

`demo.py` does the same from the command line and saves the attention maps overlaid on the image:

```bash
python demo.py --image cxr.jpg --prompts "There is pneumothorax" "There is pleural effusion"
```

> **Checkpoint contents.** The vision backbone, [RAD-DINO-MAIRA-2](https://huggingface.co/microsoft/rad-dino-maira-2), is frozen during training and its license does not allow redistribution. The SentZero checkpoint therefore holds every weight SentZero trains (LoRA adapters, feature aggregation, transformer blocks, text encoder, modulation layers), and `load_pretrained` fetches the backbone from Microsoft's repository. By using it you accept the backbone's license terms.

## Data

All datasets live under one root directory. The annotation files (`.json`, `.csv`, `.txt`) are provided in the [`data/` folder of the Hugging Face repository](https://huggingface.co/hangyulmd/SentZero/tree/main/data) with this exact layout; the images must be downloaded from the original sources.

```bash
huggingface-cli download hangyulmd/SentZero --include "data/*" --local-dir .
# -> ./data is the dataset root; place the images as shown below
```

```
data/
├── MIMIC-CXR/
│   ├── train.json, validate.json            # sentences + structured tuples (pretraining)
│   └── mimic-cxr-jpg/2.1.0/files/p10/...    # images
├── MS-CXR/test.json
├── OpenI/
│   ├── openi_multi_label_image.csv, openi_multi_label_text.json, custom.csv
│   └── images/images_normalized/*.png
├── ChestXray14/
│   ├── chestxray14_test_image.csv, chestxray14_test_text.json, test_list.txt
│   └── images/*.png
├── PadChest/
│   ├── padchest_multi_label_image.csv, padchest_multi_label_text.json, manual_image.json
│   └── images/*.png
├── ChestXDet10/
│   ├── chestXDet10_test_image.csv, chestXDet10_test_text.json, test.json
│   └── test_data/*.png
└── Chexpert/
    ├── chexpert5_test_image.csv, chexpert5_test_text.json, test_labels.csv
    └── test/patient*/study*/*.jpg
```

| Dataset | Used for | Images |
|---|---|---|
| MIMIC-CXR | pretraining | [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) (credentialed PhysioNet access). Keep the `files/` tree as distributed. |
| MS-CXR | grounding | Uses the MIMIC-CXR-JPG images above. Phrase–box annotations are from [MS-CXR](https://physionet.org/content/ms-cxr/0.1/), test split from [MedRPG](https://github.com/eraserNut/MedRPG/tree/master/data/MS_CXR). |
| Open-I | classification | [Kaggle: chest-xrays-indiana-university](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) → `OpenI/images/images_normalized/`. |
| ChestXray14 | classification | [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) → extract all `images_*.tar.gz` into `ChestXray14/images/`. |
| PadChest | classification | [BIMCV PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) → `PadChest/images/`. Only the 39,053 manually labeled images are needed. |
| ChestXDet10 | classification, grounding | `test_data.zip` of [ChestX-Det10](https://github.com/Deepwise-AILab/ChestX-Det10-Dataset) → `ChestXDet10/test_data/`. |
| CheXpert | classification | [CheXpert test set](https://stanfordaimi.azurewebsites.net/datasets/23c56a0d-15de-405b-87c8-99c30138950c) (500 patients; see [cheXpert-test-set-labels](https://github.com/rajpurkarlab/cheXpert-test-set-labels)) → `Chexpert/test/`. |

The benchmark splits, prompts and labels of Open-I, ChestXray14, PadChest, ChestXDet10 and CheXpert follow [CARZero](https://github.com/laihaoran/CARZero). The finding sentences (`key_phrases`) of MIMIC-CXR are those of [RadZero](https://github.com/deepnoid-ai/RadZero), extracted from the *findings* section with Llama3-70B-Instruct.

### Abstract-level sentence mapping

`train.json` / `validate.json` already contain the structured tuples (`mapping_phrases`) used in the paper. To regenerate them, or to apply the mapping to your own sentences:

```bash
pip install vllm
# 1. query Qwen3-Next-80B for every unique sentence
python data_preparation/abstract_level_mapping.py generate \
    --annotations data/MIMIC-CXR/train.json data/MIMIC-CXR/validate.json --output llm_outputs.json
# 2. parse the answers and write `mapping_phrases` into the annotation files
python data_preparation/abstract_level_mapping.py apply \
    --annotations data/MIMIC-CXR/train.json data/MIMIC-CXR/validate.json \
    --llm_outputs llm_outputs.json --output_dir mapped/
```

Each image entry then looks like:

```json
{
  "dicom_id": "p10/p10000032/s50414267/02aa804e-bde0afdd-112c0b34-7bc16630-4e384014.jpg",
  "key_phrases": ["There are bilateral nodular opacities", "There is no pleural effusion"],
  "mapping_phrases": [
    [{"anatomy": "lung", "presence": "yes", "topic": "nodular opacity"}],
    [{"anatomy": "pleura", "presence": "no", "topic": "effusion"}]
  ]
}
```

At training time every tuple becomes the abstract sentence *"There [is / may be / is no] [topic]"*. LLM answers that cannot be parsed (about 0.04% of the sentences in our run) are listed in `mapped/unparsed.json`; we corrected those by hand, and corrections can be passed back with `--manual_fixes`.

## Evaluation

```bash
python evaluate.py --data_root data
```

This runs zero-shot classification (macro AUROC) on Open-I, ChestXray14, PadChest, ChestXDet10 and CheXpert, and zero-shot grounding (pointing game accuracy) on ChestXDet10 and MS-CXR, and writes `results.json`. Use `--classification` / `--grounding` to select benchmarks and `--checkpoint` to evaluate your own model:

```bash
python evaluate.py --data_root data --checkpoint outputs/sentzero/best --classification CheXpert --grounding MS-CXR
```

## Training

```bash
torchrun --nproc_per_node=4 train.py data.root=data
```

The default configuration, [`configs/sentzero.yaml`](configs/sentzero.yaml), is the setting of the paper: 4 GPUs × 64 images (batch size 256), AdamW with learning rate 1e-4 and a cosine schedule, bf16 with DeepSpeed ZeRO-2, up to 20 epochs with early stopping (patience 3) on the validation loss. Training takes about 5 hours on four H200 GPUs; at 518 × 518 px a batch of 64 needs a large-memory GPU, so lower `train.per_device_train_batch_size` on smaller ones (the contrastive batch is the batch of all GPUs together). The best checkpoint is saved to `<output_dir>/best`.

Any value of the configuration can be overridden on the command line. The ablations of the paper correspond to:

| Component | Option to disable it |
|---|---|
| Multi-layer feature aggregation | `model.fusion_layers=[]` |
| Abstract-level mapping | `data.add_mapping=false` |
| Sentence-conditioned modulation | `model.use_modulation=false` |
| False-negative mitigation | `model.fn_strategy=none` |

`model.fn_strategy=masking` and `model.fn_strategy=transition` train the two alternative false-negative strategies compared in the paper (removing false-negative pairs from the contrastive loss, or relabeling them as positives).

## Repository structure

```
sentzero/
├── configuration.py      # SentZeroConfig
├── modeling.py           # SentZeroModel: encoders, sentence-patch attention, modulation, training step
├── losses.py             # contrastive loss, false-negative detection and patch attraction loss
├── data.py               # MIMIC-CXR sentence dataset and collator
└── evaluation/           # zero-shot classification and grounding benchmarks
configs/sentzero.yaml     # model, data and training configuration
train.py                  # pretraining
evaluate.py               # zero-shot evaluation
demo.py                   # single-image inference with attention maps
data_preparation/         # LLM-based abstract-level sentence mapping
```

## Citation

```bibtex
@inproceedings{yoon2027sentzero,
  title     = {SentZero: An Enhanced Sentence-Centric Vision-Language Pretraining for Multi-Task Zero-Shot Chest X-Ray Analysis},
  author    = {Yoon, Hangyul and Lee, Hyungyung and Choi, Edward and Yang, Eunho},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This codebase builds on [RadZero](https://github.com/deepnoid-ai/RadZero), and the evaluation protocol follows [CARZero](https://github.com/laihaoran/CARZero). SentZero uses [RAD-DINO-MAIRA-2](https://huggingface.co/microsoft/rad-dino-maira-2) and [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) as its vision and text backbones.

## License

The code and the SentZero weights are released under [CC BY-NC 4.0](LICENSE) for non-commercial research use. The model is not a medical device and must not be used for clinical decisions. The vision backbone and the datasets are subject to their own licenses and data use agreements.
