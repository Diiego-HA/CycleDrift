# CycleDrift: One-Step Unpaired Image Translation with Drifting Models

<p align="center">
  <a href="https://arxiv.org/abs/2612.07383"><img src="https://img.shields.io/badge/arXiv-2612.07383-b31b1b.svg" alt="arXiv"></a>
  <a href="https://diiego-ha.github.io/CycleDrift/"><img src="https://img.shields.io/badge/Project-Page-blue.svg?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/Diiego-HA/CycleDrift"><img src="https://img.shields.io/badge/HuggingFace-Models-yellow.svg" alt="Hugging Face models"></a>
</p>

<p align="center"><a href="docs/static/readme/method_overview.webp"><img src="docs/static/readme/method_overview.webp" width="100%" alt="CycleDrift Method Overview"></a></p>

Official PyTorch implementation of *CycleDrift: One-Step Unpaired Image Translation with Drifting Models*, with code for training, inference and evaluation.

## Overview

**CycleDrift** performs **one-step unpaired image-to-image translation** between domains A and B. It couples two DiT
generators (A → B and B → A) under cycle consistency and the non-adversarial drifting objective of
[Generative Modeling via Drifting](https://lambertae.github.io/projects/drifting/) (Deng et al., NeurIPS 2026). We also
provide **CycleDrift-Z**, which adds a discrete latent code on top of CycleDrift, enabling **multimodal translation**.

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Datasets](#datasets)
- [Feature Extractors](#feature-extractors)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Quantitative Results](#quantitative-results)
- [Qualitative Results](#qualitative-results)
- [License](#license)
- [Citation](#citation)

## Installation

```bash
git clone https://github.com/Diiego-HA/CycleDrift
cd CycleDrift
conda env create -f environment.yml      # creates the env `cycledrift`
conda activate cycledrift
```

Training needs a CUDA GPU with enough memory for the chosen feature extractor (see [Training](#training)). Inference and evaluation run on any CUDA GPU.

## Quick Start

The models used in the paper are on Hugging Face
([`Diiego-HA/CycleDrift`](https://huggingface.co/Diiego-HA/CycleDrift)) and are downloaded by `--model`:

| Task | Translations | `cycledrift` | `cycledrift-z` |
|---|---|---|---|
| `afhq_cat2dog` | Cat ↔ Dog | ✓ | ✓ |
| `afhq_dog2wild` | Dog ↔ Wild | ✓ | ✓ |
| `celebahq_male2female` | Male ↔ Female | ✓ | ✓ |
| `edges2shoes` | Edges → Shoes | ✓ | ✓ |
| `sar2rgb` | SAR → RGB | ✓ | ✓ |

`--direction AB` translates from the first to the second domain (e.g. Cat → Dog) and `--direction BA` the other way
(e.g. Dog → Cat).

```bash
# Male -> Female with CycleDrift
python translate.py --model celebahq_male2female/cycledrift --direction AB --input_dir my_faces/ --output_dir out/m2f

# Dog -> Cat with CycleDrift-Z (10 translations per image, one random code each)
python translate.py --model afhq_cat2dog/cycledrift-z --direction BA --input_dir my_dogs/ --output_dir out/dog2cat
```

The code automatically resizes images to 256×256.

## Datasets

`scripts/prepare_data.py` builds `<out_root>/<task>/{trainA,trainB,testA,testB}/` as in the paper:

| Task | Command |
|---|---|
| `afhq_cat2dog`, `afhq_dog2wild` | `python scripts/prepare_data.py afhq` |
| `celebahq_male2female` | `python scripts/prepare_data.py celebahq`|
| `edges2shoes` | `python scripts/prepare_data.py edges2shoes` |
| `sar2rgb` | `python scripts/prepare_data.py sar2rgb` |

- **AFHQ v2**: Official
  train/test split ([StarGAN v2](https://github.com/clovaai/stargan-v2)) with the untouched 512×512 PNGs.
- **CelebA-HQ**: The StarGAN v2 <i>male/female</i> split, read from [Hugging Face](https://huggingface.co/datasets/mattymchen/celeba-hq). Exact pixel duplicates are
  dropped (24 training images).
- **Edges2Shoes**: Official images ([pix2pix](https://github.com/phillipi/pix2pix)) are 512×256 and are split into edges (left) and
  shoes (right).
- **SAR2RGB**: [WHU-OPT-SAR](https://github.com/AmberHen/WHU-OPT-SAR-dataset) (Li et al., 2022) as 512×512 tiles
  ([Hugging Face mirror](https://huggingface.co/datasets/yedvvard/whu-opt-sar-partition512)), sorted into the official train/test split.

Re-running a command resumes an interrupted download and skips the datasets that are already complete. Other datasets
work with the same layout (`trainA/ trainB/ testA/ testB/`, flat folders of images).

## Feature Extractors

The drifting loss is computed in the feature space of a frozen encoder, selected with `train.py --features`
(`mae640`, the default, `mae256` or `dinov2`). The selected encoder is downloaded automatically the first time you train
with it. Inference and evaluation do not need it.

- **MAE-640 / MAE-256** are the pretrained latent MAEs released with
  [Generative Modeling via Drifting](https://github.com/lambertae/drifting).
  - The official checkpoints are JAX files on [Hugging Face](https://huggingface.co/Goodeat/drifting). They are converted to PyTorch once and stored in
    `$CYCLEDRIFT_CACHE/mae/<id>/` (default `.cache/cycledrift/mae/<id>/`).
  - On clusters whose compute nodes have no internet access, fetch them on a login node first:
    ```bash
    python scripts/download_mae.py mae640  # add mae256 for the ablation
    ```
- **DINOv2-B** (`facebook/dinov2-base`, blocks 1, 3, 5, 7, 9, 11) is downloaded from the Hugging Face Hub by
  `transformers`.

## Training

```bash
# Train CycleDrift on CelebA-HQ
python train.py --data_dir data/celebahq_male2female --output_dir runs/m2f_cycledrift --method cycledrift

# Train CycleDrift-Z on CelebA-HQ
python train.py --data_dir data/celebahq_male2female --output_dir runs/m2f_cycledrift_z --method cycledrift-z
```

Both directions are trained jointly (one shared objective). The first run encodes the training images with the SD-VAE
and caches the latents in `<data_dir>/cache/`; later runs reuse them. With the MAE extractors, training then works
entirely in latent space. A checkpoint is saved every
`--save_every` steps (default 1000) to `<output_dir>/checkpoint.pt`; to continue an interrupted run, repeat the same
command with `--resume`. Changed hyperparameters are refused.

The defaults in `cycledrift/config.py` are the paper's recipe, the same for every dataset. The only per-dataset setting is
which domains get a code in CycleDrift-Z: on Edges2Shoes and SAR2RGB only the photographic domain B (shoes, RGB) gets
one, since the edge map or SAR image is fully determined by the photo. Every hyperparameter can be changed from the command line, for example:

```bash
# Train CycleDrift on CelebA-HQ changing the weight of the cycle-consistency loss
python train.py --data_dir data/celebahq_male2female --output_dir runs/m2f_lcyc10 --method cycledrift --lambda_cyc 10
```

Training cost of 30k steps on one NVIDIA A100 (from the supplementary material):

| Feature Extractor | Training Time (CycleDrift / -Z) | Peak GPU Memory (CycleDrift / -Z) |
|---|---|---|
| MAE-256 | 15.2 / 16.4 h | 20.3 / 22.5 GB |
| MAE-640 (default) | 26.1 / 27.4 h | 40.7 / 43.0 GB |
| DINOv2-B | 47.7 / 49.3 h | 26.9 / 29.1 GB |

**Note:** Training uses bf16 autocast on GPUs with compute capability 8.0 or higher (A100, H100, RTX 30xx and newer)
and fp32 on older GPUs, which is slower and needs more memory.

## Inference

```bash
# CycleDrift-Z inference on CelebA-HQ (Male → Female)
python translate.py --weights runs/m2f_cycledrift_z --direction AB --input_dir data/celebahq_male2female/testA --output_dir runs/m2f_cycledrift_z/translations/AB
```

`--weights` takes a `train.py` output folder or a model folder downloaded from
[Hugging Face](https://huggingface.co/Diiego-HA/CycleDrift); `--model <task>/<method>` downloads a released model
directly (see [Quick Start](#quick-start)). Each image is resized to 256×256, encoded with the SD-VAE, translated in a
single generator pass and decoded to `<stem>.png`. For CycleDrift-Z, `--num_codes` translations (default 10) are
written per image, `<stem>__z00.png … <stem>__z09.png`, each with a uniformly drawn code. Alternatively, codes can be chosen and interpolable (64 codes by default):

```bash
# CycleDrift-Z inference on Dog → Cat using the same codes for every image
python translate.py --model afhq_cat2dog/cycledrift-z --direction BA --input_dir my_dogs/ --output_dir out/dog2cat --codes 3 17

# CycleDrift-Z inference on Dog → Cat interpolating two latent codes in 8 steps
python translate.py --model afhq_cat2dog/cycledrift-z --direction BA --input_dir my_dogs/ --output_dir out/dog2cat --interpolate 3 17 --interp_steps 8
```

## Evaluation

```bash
# Evaluate CycleDrift-Z on CelebA-HQ
python evaluate.py --translations runs/m2f_cycledrift_z/translations --data_dir data/celebahq_male2female
```

`evaluate.py` scores translated images on disk, so it does not need the model. `<translations>/AB/` holds the
translations of `<data_dir>/testA` (reference: `testB`) and `<translations>/BA/` those of `testB` (reference: `testA`). Translations must keep the name of their source image (as written by `translate.py`). It prints a table and writes `<translations>/metrics.json`. Translations are 256×256 and reference images
are resized to 256×256. The metric networks (Inception, CLIP, DINOv2-L, DINO ViT-B/8, LPIPS) are downloaded on first
use.

## Quantitative Results

CycleDrift translates an image in a single generator pass. Compared with other unpaired translation methods on realism
(mean CMMD over six translation tasks) and generation latency, it matches the realism of the diffusion-based CycleDiff
at 296× lower latency:

<p align="center"><a href="docs/static/readme/teaser_latency_realism.webp"><img src="docs/static/readme/teaser_latency_realism.webp" width="60%" alt="Realism (mean CMMD) against latency: CycleDrift matches CycleDiff's realism at about 0.03 s instead of 9 s"></a></p>

Furthermore, CycleDrift-Z unlocks multimodal translation at almost no extra inference cost (one NVIDIA A100, batch 1):

| Model | Parameters | Generation Latency | Peak GPU Memory |
|---|---|---|---|
| CycleDrift | 85.1M | 30.4 ms | 0.88 GB |
| CycleDrift-Z | 128.9M | 30.9 ms | 1.05 GB |

### Reproducibility

The released models were used for the numbers in the paper. For example, to rescore CycleDrift on Cat ↔ Dog:

```bash
python scripts/prepare_data.py afhq --out_root data
python translate.py --model afhq_cat2dog/cycledrift --direction AB --input_dir data/afhq_cat2dog/testA --output_dir eval/afhq_cat2dog/cycledrift/AB
python translate.py --model afhq_cat2dog/cycledrift --direction BA --input_dir data/afhq_cat2dog/testB --output_dir eval/afhq_cat2dog/cycledrift/BA
python evaluate.py --translations eval/afhq_cat2dog/cycledrift --data_dir data/afhq_cat2dog
```

To retrain and evaluate the models of the main table (AFHQ and CelebA-HQ) with the paper's recipe:

```bash
python scripts/prepare_data.py afhq
python scripts/prepare_data.py celebahq
bash scripts/reproduce_paper.sh
```

To measure the inference cost of a model with our protocol:

```bash
# Inference cost for CycleDrift
python benchmark.py --model celebahq_male2female/cycledrift --direction AB
```

## Qualitative Results

<div align="center">
<b>Comparison across translation tasks (CycleDrift)</b>
</div>
<p align="center"><a href="docs/static/readme/qualitative_comparison.webp"><img src="docs/static/readme/qualitative_comparison.webp" width="80%" alt="Translations of CycleDrift, CycleGAN, CycleGAN-Turbo and CycleDiff on the six AFHQ and CelebA-HQ directions"></a></p>

<div align="center">
<b>Code consistency (CycleDrift-Z).</b> The code sets the appearance; the input the shape.
</div>
<p align="center"><a href="docs/static/readme/code_consistency_edges2shoes.webp"><img src="docs/static/readme/code_consistency_edges2shoes.webp" width="80%" alt="CycleDrift-Z on Edges to Shoes: three edge sketches translated with four fixed codes"></a></p>

<div align="center">
<b>Latent interpolation (CycleDrift-Z).</b> Corner images use discrete codes; the others mix them.
</div>
<p align="center"><a href="docs/static/readme/interpolation_male2female.webp"><img src="docs/static/readme/interpolation_male2female.webp" width="80%" alt="CycleDrift-Z on Male to Female: one input face and a 5 by 5 grid of translations whose codes mix four one-hot codes at the corners"></a></p>

## License

The code is released under the [MIT License](LICENSE). However, the pre-trained weights are for non-commercial use only, as they are subject to the license terms of the datasets they were trained on.

## Citation

```bibtex
@article{hernandezanton2026cycledrift,
  title   = {{CycleDrift}: One-Step Unpaired Image Translation with Drifting Models},
  author  = {Hern{\'a}ndez Ant{\'o}n, Diego and Sulun, Serkan and Zhu, Yuanzhi and Butt, Muhammad Atif and {van de Weijer}, Joost},
  journal = {arXiv preprint arXiv:2612.07383},
  year    = {2026}
}
```

CycleDrift builds on the drifting framework. Please consider also citing:

```bibtex
@inproceedings{deng2026drifting,
  title     = {Generative Modeling via Drifting},
  author    = {Deng, Mingyang and Li, He and Li, Tianhong and Du, Yilun and He, Kaiming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```