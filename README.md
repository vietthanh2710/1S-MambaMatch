<div align="center">

# 1S-MambaMatch

### A semi-supervised and One-shot learning framework with Multi-input Visual State Space Model for skin lesion segmentation

[Viet-Thanh Nguyen](https://vietthanh2710.github.io/viet-thanh-nguyen/) ·
[Gia-Bao Truong](https://giabao804.github.io/) ·
[Van-Truong Pham](https://sites.google.com/site/truongpvsite)<sup>\*</sup> ·
[Thi-Thao Tran](https://sites.google.com/site/thaott3i/)<sup>\*</sup>

Hanoi University of Science and Technology &nbsp;·&nbsp; <sup>\*</sup>Corresponding authors

*Biomedical Signal Processing and Control, Volume 119, Part B, 15 June 2026, 109875*

[![Project Page](https://img.shields.io/badge/Project-Page-1f4e79?style=for-the-badge)](https://vietthanh2710.github.io/1S-MambaMatch-webpage/)
[![Paper](https://img.shields.io/badge/Paper-BSPC%202026-d9584a?style=for-the-badge)](https://www.sciencedirect.com/science/article/abs/pii/S1746809426004295)
[![License](https://img.shields.io/badge/License-MIT-2e8b57?style=for-the-badge)](LICENSE)

<a href="https://vietthanh2710.github.io/1S-MambaMatch-webpage/">
  <img src="assets/training_flow.gif" alt="Animated overview of one 1S-MambaMatch training iteration" width="800"/>
</a>

<em>One training iteration, step by step. The <a href="https://vietthanh2710.github.io/1S-MambaMatch-webpage/">project page</a> has the interactive version, where every step can be paused and scrubbed.</em>

</div>

This is the official repository for the paper
**[1S-MambaMatch: A semi-supervised and One-shot learning framework with Multi-input Visual State Space Model for skin lesion segmentation](https://www.sciencedirect.com/science/article/abs/pii/S1746809426004295)**.

## Overview

Annotating skin lesions is costly, which limits fully supervised segmentation. 1S-MambaMatch combines one-shot learning with weak-to-strong consistency regularization: a single support image–mask pair guides the segmentation of every query through the MIVSS bottleneck, while an EMA teacher and an Adaptive Self-supervised Loss let the model learn from unlabeled images.

- Unified **one-shot + semi-supervised framework**
- Plug-and-play **Multi-input Visual State Space Model (MIVSS)** few-shot module
- **Adaptive self-supervised loss** for better learning from unlabeled data
- Compact: **3.7M** parameters, **26.88 ms** per image and **79.5 MB** peak memory for a 3×192×256 input

## Method

<p align="center">
  <img src="assets/overview.png" alt="Overview of 1S-MambaMatch" width="700"/>
</p>

<p align="center">
  <em>Overview of the proposed 1S-MambaMatch framework.</em>
</p>

The MIVSS bottleneck reinforces the query feature with the support feature and the support mask. Its core, the Interleaved Multi-input Selective Scan, places each query patch next to the support patch at the same position, unfolds the pairs along four scan directions, and feeds them, together with the mask feature, to a state-space block with two inputs.

<p align="center">
  <a href="https://vietthanh2710.github.io/1S-MambaMatch-webpage/">
    <img src="assets/mivss.gif" alt="Animated walk-through of the MIVSS bottleneck and the Interleaved Multi-input Selective Scan" width="800"/>
  </a>
</p>

<p align="center">
  <em>Inside the MIVSS bottleneck. Image patches stand in for feature tokens.</em>
</p>

## Results

Segmentation accuracy of 1S-MambaMatch for three labeled-data ratios (number of labeled samples in parentheses):

| Dataset   | Labeled data | DSC ↑  | IoU ↑  |
| :-------- | :----------- | :----: | :----: |
| ISIC 2018 | 10% (208)    | 0.8780 | 0.8038 |
| ISIC 2018 | 25% (520)    | 0.8867 | 0.8140 |
| ISIC 2018 | 50% (1037)   | 0.8909 | 0.8194 |
| PH2       | 10% (16)     | 0.9229 | 0.8612 |
| PH2       | 25% (40)     | 0.9427 | 0.8936 |
| PH2       | 50% (80)     | 0.9452 | 0.8982 |

Inference efficiency for a 3×192×256 input:

| Params | FLOPs  | Inference time | Peak memory |
| :----: | :----: | :------------: | :---------: |
| 3.686M | 3.527G |    26.88 ms    |   79.5 MB   |

The comparison with nine other methods and the qualitative results are on the [project page](https://vietthanh2710.github.io/1S-MambaMatch-webpage/) and in the paper.

## Project layout

- `configs/`: experiment configs (YAML)
- `datasets/`: ISIC `.npz` dataset + augmentations + few-shot batch sampler
- `models/`: U-Net backbone (`oneshotmambaunet.py`) + MIVSS few-shot block (`mivss.py`)
- `engine/`: train / eval loops, losses, EMA utils, checkpointing
- `scripts/`: entrypoints (`train.py`, `supervised.py`)
- `utils/`: I/O, metrics, meters, seeding

## Setup

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place your dataset at `data/ISIC2018_train.npz` (or edit the config).

Expected `.npz` keys:
- **`image`**: `(N, H, W, 3)` (uint8)
- **`mask`**: `(N, H, W)` (uint8) where foreground is `1`

## Train

Semi-supervised
```bash
python -m scripts.train --config configs/isic18_semi_1shot.yaml
```
Supervised
```bash
python -m scripts.supervised --config configs/isic18_semi_1shot.yaml
```

Outputs (checkpoints + a `last.pth`) go to `outputs/` by default.

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{nguyen2026mambamatch,
  title     = {1S-MambaMatch: A Semi-supervised and One-shot Learning Framework with Multi-input Visual State Space Model for Skin Lesion Segmentation},
  author    = {Nguyen, Viet-Thanh and Truong, Gia-Bao and Pham, Van-Truong and Tran, Thi-Thao},
  journal   = {Biomedical Signal Processing and Control},
  volume    = {119},
  pages     = {109875},
  year      = {2026},
  publisher = {Elsevier},
  doi       = {10.1016/j.bspc.2026.109875}
}
```

## License

Released under the [MIT License](LICENSE).
