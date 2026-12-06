# Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing <!-- omit in toc -->

[![Python 3.12](https://img.shields.io/badge/python-3.12+-blue?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![torch](https://img.shields.io/badge/torch-2.13.0-green?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![torchvision](https://img.shields.io/badge/torchvision-0.28.0-green?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![diffusers](https://img.shields.io/badge/diffusers-0.39.0-green)](https://github.com/huggingface/diffusers/)

### [🌐 Project page](https://hilamanor.github.io/InspirationSliders) | [📄 Arxiv](https://arxiv.org/abs/2612.11002) | [🤗 Demo](https://huggingface.co/spaces/hilamanor/InspirationSliders) | [🔗 Colab](https://colab.research.google.com/drive/1L5TuZvXhbD064EBSuhrVshtvRBCB6R0S) <!-- omit in toc -->

This repository contains the official code release for ***Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing***.

**TL;DR:** A training-free method for exploring how a single reference can inspire many different edits.

![teaser image](figures/teaser.png)

## Table of Contents <!-- omit in toc -->

- [Requirements](#requirements)
- [Dataset](#dataset)
- [Usage Example](#usage-example)
- [Citation](#citation)

## Requirements

```bash
python -m pip install -r requirements.txt
```

## Dataset

We provide the links to all images used in the paper in `data/data.csv`, along with their used crop and resize information.  

The images themselves are not included here to prevent redistribution according to their licensing terms. Licenses are separate for [Pexels](https://www.pexels.com/license), [Unsplash](https://unsplash.com/license), and [Pixabay](https://pixabay.com/service/license-summary/).

You can download the images and crop them according to the CSV file via `data/prepare_dataset.py`.
Unsplash and Pixabay require API keys for automatic donwloads. If you don't have API keys, you can manually download the original image and pass the directory containing them to `data/prepare_dataset.py` for automatic cropping and resizing.

## Usage Example

To run Inspiration Sliders, use `inference.py` with a YAML configuration file:

```bash
python inference.py --config configs/example.yaml --output outputs/example_yaml
```

You can provide many examples via the same YAML file.

- Image paths in the YAML are relative to the working directory. 
- `src_prompt` is required; omitting `insp_prompt` uses `src_prompt` for both images. An explicitly empty or `null` prompt fails validation.
- `insp_tar_txt` is required and identifies the subject phrase in `insp_prompt` used for feature selection. `src_tar_txt` identifies the subject phrase in `src_prompt`; omitting it uses `insp_tar_txt` for both images.

By default, the script generates a grid of 3 cutoff scales (`(4,4), (6,5), (4,3)`) and 8 magnitudes for each pair.  

- Specify `--cutoff_scales` to override the default cutoff scales, e.g., `--cutoff_scales (4,4)`.
- Specify `--magnitudes` to override the default magnitudes, e.g., `--magnitudes 0.125 0.25 0.5 1.0`.

## Citation

If you found our work useful for your research, please cite our paper:

```latex
@article{manor2026inspiration,
  title={Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing},
  author={Manor, Hila and Kleiner, Matan and Michaeli, Tomer},
  journal={arXiv preprint arXiv:2612.11002},
  year={2026}
}
```
