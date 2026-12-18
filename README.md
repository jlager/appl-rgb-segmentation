# APPL RGB Segmentation

Code and numerical results for *Vision transformers enable advanced plant phenotyping in controlled environments*.

This repository compares fixed color thresholding, U-Nets, and vision transformers for binary plant segmentation using images from Oak Ridge National Laboratory’s Advanced Plant Phenotyping Laboratory (APPL).

<table>
  <tr>
    <td width="19.33%" align="center"><strong>Input</strong></td>
    <td width="26.89%" align="center"><strong>Image</strong></td>
    <td width="26.89%" align="center"><strong>Accumulated weight</strong></td>
    <td width="26.89%" align="center"><strong>Accumulated mask</strong></td>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="docs/assets/rgb-tile-white.svg" width="180" alt="An RGB image tile containing poplar leaves against a blue background">
    </td>
    <td colspan="3" rowspan="5" align="center" valign="top">
      <img src="docs/assets/hann-tiling-inference.gif" width="100%" alt="Animated overlapping inference on a side-view poplar image: tiles move across the image, Hann weights accumulate, and weighted segmentation predictions combine into a whole-plant mask">
    </td>
  </tr>
  <tr>
    <td align="center"><strong>Output</strong></td>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="docs/assets/predicted-tile-white.svg" width="180" alt="The corresponding binary plant segmentation tile">
    </td>
  </tr>
  <tr>
    <td align="center"><strong>Weight</strong></td>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="docs/assets/hann-window-white.svg" width="180" alt="A two-dimensional Hann window with greatest weight at the center and decreasing weight toward the edges">
    </td>
  </tr>
</table>

Overlapping image tiles are segmented independently. A 2D Hann window emphasizes each tile's center, blending overlapping predictions before the final mask is formed.

## Model architectures

Both model families segment image tiles and reconstruct a full-image mask using the same inference pipeline. Encoders can be initialized from pretrained weights or trained from scratch.

### Vision transformer

![Vision transformer segmentation architecture: RGB images are divided into tiles, encoded by transformer blocks, and decoded into segmentation predictions.](docs/assets/vit-architecture.png)

A ViT encoder represents each tile as image patches. A convolutional decoder upsamples the encoded features to produce a prediction for each pixel.

<details>
<summary>Compare the U-Net architecture</summary>

![U-Net segmentation architecture: a ResNet encoder extracts features at multiple scales, and a U-Net decoder combines them through skip connections to produce segmentation predictions.](docs/assets/unet-architecture.png)

The U-Net baseline uses a ResNet encoder and a decoder with skip connections to recover spatial detail.

</details>

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jlager/appl-rgb-segmentation.git
cd appl-rgb-segmentation
uv sync --locked
```

Run all commands below from the repository root. Generating tables and Figure 4 from the included CSVs runs on CPU. Training and learned-model inference use a CUDA GPU.

## Included data

The repository includes split metadata, training logs, image-level segmentation metrics, and phenotype measurements. These files support regeneration of the numerical tables and Figure 4.

Apart from the illustrative examples above, images, segmentation masks, and trained checkpoints are not included. Preprocessing, training, inference, and recomputing phenotype measurements from masks require those additional inputs.

```text
data/metadata/        Training, validation, test, and generalization splits
outputs/logs/         Training and validation histories
outputs/metrics/      Image-level Dice scores and recorded inference times
outputs/phenotypes/  Measurements and errors for mask-derived traits
```

## Reproduce the results

### Main tables

```bash
mkdir -p outputs/tables

uv run --locked python evaluation/1_segmentation_accuracy.py > outputs/tables/1_segmentation_accuracy.tex
uv run --locked python evaluation/2_testing_accuracy.py > outputs/tables/2_testing_accuracy.tex
uv run --locked python evaluation/3_generalization_accuracy.py > outputs/tables/3_generalization_accuracy.tex
```

These scripts report overall segmentation accuracy, test accuracy by species and view, and generalization accuracy by species. Model configurations are selected using validation Dice and then evaluated on the test and generalization sets.

### Supplementary tables

```bash
uv run --locked python evaluation/S1_segmentation_accuracy.py --results-csv outputs/tables/supplement_results.csv > outputs/tables/S1.tex
uv run --locked python evaluation/S2_testing_accuracy_by_species_modality.py > outputs/tables/S2.tex
uv run --locked python evaluation/S3_generalization_accuracy_by_species_modality.py > outputs/tables/S3.tex
uv run --locked python evaluation/S4_effect_of_pretraining.py > outputs/tables/S4.tex
uv run --locked python evaluation/S5_effect_of_overlapping_inference.py > outputs/tables/S5.tex
uv run --locked python evaluation/S6_inference_time.py > outputs/tables/S6.tex
uv run --locked python evaluation/S7_threshold_accuracy.py > outputs/tables/S7.tex
uv run --locked python evaluation/S8_phenotype_errors.py > outputs/tables/S8.tex
```

| Table | Contents |
| --- | --- |
| S1 | Segmentation accuracy for all 32 learned configurations |
| S2 | Test accuracy by species and camera view |
| S3 | Generalization accuracy by species and camera view |
| S4 | Effect of pretraining |
| S5 | Effect of overlapping inference |
| S6 | Recorded inference times |
| S7 | Fixed-threshold segmentation accuracy |
| S8 | Errors in five mask-derived plant traits |

The CSV export contains statistics across configurations, splits, inference methods, and species/view groups.

### Figure 4

```bash
uv run --locked python evaluation/F4_phenotype_accuracy.py
```

Writes `outputs/figures/F4_phenotype_accuracy.pdf` and `.png`.

Figure 4 and Table S8 compare projected area, central width, central height, solidity, and perimeter against measurements from manual masks.

Dice is reported as a percentage. Standard deviations describe variation across images. S4 and S5 use paired image-level differences in percentage points. Phenotype errors are reported as MAE and MAE normalized by the interquartile range of manual measurements. Inference times summarize the recorded runs and should be interpreted as descriptive timings.

## Train and evaluate models

### Prepare inputs

Paths and shared settings are defined in `config.py`. Expected raw inputs are:

```text
data/raw/images/<modality-species>/*.png
data/raw/masks/**/SegmentationClass/*.png
data/raw/metadata/metadata.csv
```

Convert images and masks, then generate the dataset splits:

```bash
uv run --locked python preprocessing/01_convert_raw_images_to_memmaps.py
uv run --locked python preprocessing/03_convert_raw_masks_to_memmaps.py
uv run --locked python preprocessing/07_train_val_test_split.py
uv run --locked python preprocessing/08_generalization_split.py
```

Generate training regions for both tile sizes by setting `TILE_SIZE` to `224` and then `448` in `preprocessing/05_convert_masks_to_rois.py`, running it once for each:

```bash
uv run --locked python preprocessing/05_convert_masks_to_rois.py
```

### Train

```bash
uv run --locked python train.py --backbone vit_base_patch8_224 --tile_size 448 --device 0
```

Pretrained encoder weights are enabled by default. Add `--no-pretrained` to train from scratch.

Supported backbones:

```text
resnet34, resnet50, resnet101, resnet152
vit_small_patch8_224, vit_small_patch16_224
vit_base_patch8_224, vit_base_patch16_224
```

Supported tile sizes are `224` and `448`. Checkpoints are saved in `outputs/checkpoints/` and training logs in `outputs/logs/`.

### Evaluate

```bash
uv run --locked python test.py --backbone vit_base_patch8_224 --tile_size 448 --device 0 --inference_mode hann
```

Use the same backbone, tile size, and pretraining setting used for training. Inference modes are `hann` for overlapping tiles with Hann weighting and `classical` for non-overlapping tiles.

For the fixed-threshold baseline:

```bash
uv run --locked python test.py --backbone threshold --threshold 0.2
```

Evaluation writes metrics to `outputs/metrics/` and predicted masks to `outputs/masks/`. Existing masks are reused; add `--overwrite_masks` to regenerate them.

### Recompute phenotype measurements

With manual and predicted masks available:

```bash
uv run --locked python evaluation/S8_phenotype_errors.py --recompute > outputs/tables/S8.tex
uv run --locked python evaluation/F4_phenotype_accuracy.py
```

Measurements use PlantCV 4.11.3. Without `--recompute`, the S8 script uses the included phenotype summary.

## Citation

```bibtex
@article{milligan2026vision,
    author = {Milligan, Janou and Seethepalli, Anand and Tsaris, Aristeidis and Wang, Xiao and York, Larry and Lagergren, John},
    title = {{Vision Transformers Enable Advanced Plant Phenotyping in Controlled Environments}},
    journal = {bioRxiv},
    year = {2026},
    doi = {10.64898/2026.09.04.748299},
    url = {https://doi.org/10.64898/2026.09.04.748299},
}
```
