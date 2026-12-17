# APPL RGB Segmentation

Code for training and evaluating RGB plant segmentation models on APPL imagery.

The pipeline trains binary plant/background models from large RGB images, evaluates
whole-image Dice, and compares U-Nets with ViT segmentation models.

## Setup

```bash
uv sync --locked
```

This project uses Python 3.12+. Reproducing the tables and Figure 4 from CSVs
runs on CPU. Training and inference select a CUDA GPU with `--device`.
Recomputing phenotype measurements from masks uses PlantCV 4.11.3.

## Layout

```text
config.py          shared paths and constants
models.py          segmentation models
train.py           training script
test.py            evaluation script
preprocessing/     raw data conversion, ROI generation, split creation
evaluation/        plot and table generation from logs/metrics
outputs/           logs and metrics
```

## Data

Images, manual masks, and predicted masks are proprietary and are not distributed
with this repository. The committed split metadata and numerical results in
`outputs/metrics/`, `outputs/logs/`, and `outputs/phenotypes/` support reproduction
of the tables and Figure 4. Image identifiers use APPL artifact keys.
Preprocessing, training, inference, and recomputing phenotype measurements from
masks require private inputs.

Expected raw inputs:

```text
data/raw/images/<modality-species>/*.png
data/raw/masks/**/SegmentationClass/*.png
data/raw/metadata/metadata.csv
```

Processed data is stored as memmaps:

```text
data/images/<modality-species>/*.memmap
data/masks/<modality-species>/*.memmap
data/rois_224/<modality-species>/*.npz
data/rois_448/<modality-species>/*.npz
data/metadata/{train,val,test,generalization}.csv
```

## Preprocess

Run from the repository root.

```bash
uv run python preprocessing/01_convert_raw_images_to_memmaps.py
uv run python preprocessing/03_convert_raw_masks_to_memmaps.py
uv run python preprocessing/07_train_val_test_split.py
uv run python preprocessing/08_generalization_split.py
```

Generate ROIs for each tile size used in training. Set `TILE_SIZE` in
`preprocessing/05_convert_masks_to_rois.py` to `224` or `448`, then run:

```bash
uv run python preprocessing/05_convert_masks_to_rois.py
```

Optional visual checks:

```bash
uv run python preprocessing/02_visualize_memmap_images.py
uv run python preprocessing/04_visualize_memmap_masks.py
uv run python preprocessing/06_visualize_rois.py
```

## Train

```bash
uv run python train.py --backbone vit_base_patch8_224 --tile_size 448 --device 0
```

Pretrained backbone weights are enabled by default. Use `--no-pretrained` to
train from scratch.

Supported backbones:

```text
resnet34, resnet50, resnet101, resnet152
vit_small_patch8_224, vit_small_patch16_224
vit_base_patch8_224, vit_base_patch16_224
```

Supported tile sizes: `224`, `448`.

Training writes:

```text
outputs/checkpoints/checkpoint_model-<backbone>_<pretrained|scratch>_tile-<tile>.pt
outputs/logs/log_model-<backbone>_<pretrained|scratch>_tile-<tile>.csv
```

## Evaluate

```bash
uv run python test.py --backbone vit_base_patch8_224 --tile_size 448 --device 0 --inference_mode hann
```

Use the same `--pretrained` or `--no-pretrained` setting used for training.

Inference modes:

```text
hann        overlapping tiles with Hann-window blending
classical   non-overlapping padded tiles
```

Evaluation writes one metrics CSV per split:

```text
outputs/metrics/metrics_model-<backbone>_<pretrained|scratch>_tile-<tile>_split-<split>_inference-hann.csv
outputs/metrics/metrics_model-<backbone>_<pretrained|scratch>_tile-<tile>_split-<split>_inference-classical.csv
```

It also writes predicted PNG masks under:

```text
outputs/masks/model-<backbone>_<pretrained|scratch>_tile-<tile>_inference-<mode>/<split>/<modality-species>/*.png
```

To evaluate the fixed-threshold baseline:

```bash
uv run python test.py --backbone threshold --threshold 0.2
```

This baseline uses normalized `4G - 3B - R`, requires no trained checkpoint,
and always uses `tile-448` and `inference-none` in output names. It omits the
`pretrained`/`scratch` suffix:

```text
outputs/metrics/metrics_model-threshold_tile-448_split-<split>_inference-none.csv
outputs/masks/model-threshold_tile-448_inference-none/<split>/<modality-species>/*.png
```

Evaluation reuses saved prediction masks when present, and runs inference only
for missing masks. To force mask regeneration:

```bash
uv run python test.py --backbone vit_base_patch8_224 --tile_size 448 --device 0 --inference_mode hann --overwrite_masks
```

Splits are `train`, `val`, `test`, and `generalization`.

## Summaries

Run the following commands from the repository root after setup. They use the
committed numerical results and split metadata, with no images, masks, or
checkpoints required. Generated tables and figures remain ignored by Git.

```bash
mkdir -p outputs/tables
uv run --locked python evaluation/1_segmentation_accuracy.py > outputs/tables/1_segmentation_accuracy.tex
uv run --locked python evaluation/2_testing_accuracy.py > outputs/tables/2_testing_accuracy.tex
uv run --locked python evaluation/3_generalization_accuracy.py > outputs/tables/3_generalization_accuracy.tex
```

`1_segmentation_accuracy.py` prints a LaTeX summary for the threshold baseline
and scratch/pretrained U-Net and ViT categories. It selects each category's highest
mean validation Dice configuration across backbones and tile sizes, then reports
that same configuration's validation, test, and generalization Dice, using Hann
inference for all trained models.

`2_testing_accuracy.py` reports the same validation-selected
configurations on the test set, overall and by species/modality.
`3_generalization_accuracy.py` reports them on the generalization
set, overall and by species. Both use the summary table's categories and style.

### Phenotype accuracy figure

From the repository root, regenerate Table S8 and Figure 4 from the committed
phenotype measurements:

```bash
mkdir -p outputs/tables
uv run --locked python evaluation/S8_phenotype_errors.py > outputs/tables/S8.tex
uv run --locked python evaluation/F4_phenotype_accuracy.py
```

Figure 4 is written to `outputs/figures/F4_phenotype_accuracy.pdf` and `.png`.
The figure script reads `area_per_image.csv`, `shape_per_image.csv`, and
`phenotype_errors.csv` from `outputs/phenotypes/` and checks the eligible image
counts and all 15 panel MAEs against the pooled trait summary.

### Supplemental tables

The scripts print the final supplemental LaTeX, including captions and page layout:
S1 has side-by-side U-Net/ViT panels on one landscape page; S2 and S6 use one
landscape page each with shared model-column headings and rotated row labels;
S3 spans three landscape pages and S8 spans two portrait pages. S4, S5, and S7 each use one portrait page.
Table text is `\small`, with alternating gray rows. S1 retains validation-selection
bolding, and S2/S3 retain validation-selection daggers without winner bolding.
The generated fragments can be pasted directly into the active table section of
`supplementary.tex`; no manual panel rearrangement or caption rewriting is needed.
Keep the historical commented tables when replacing active blocks.

| Script | Table |
| --- | --- |
| `S1_segmentation_accuracy.py` | S1: all 32 trained configurations, Hann validation/test/generalization Dice |
| `S2_testing_accuracy_by_species_modality.py` | S2: all configurations, test species/modality scores |
| `S3_generalization_accuracy_by_species_modality.py` | S3: all configurations, generalization species/modality scores |
| `S4_effect_of_pretraining.py` | S4: matched pretrained-minus-scratch Dice on test and generalization |
| `S5_effect_of_overlapping_inference.py` | S5: matched Hann-minus-classical Dice on both evaluation splits |
| `S6_inference_time.py` | S6: actual generalization timing runs, by initialization and inference method |
| `S7_threshold_accuracy.py` | S7: fixed threshold Dice overall and by species and camera view on validation, test, and generalization |
| `S8_phenotype_errors.py` | S8: errors for five mask-derived traits overall and by species and camera view |

The S8 analysis compares ten mask-derived traits against manual annotations for thresholding and the
validation-selected pretrained ResNet-50 and ViT-Base/8 models (448-pixel tiles).
The CSVs retain all ten traits. Table S8 displays projected area, central width, central height, solidity,
and perimeter, matching Figure 4. All foreground components in a mask share one plant label.
Projected area and solidity come from PlantCV's size analysis. Perimeter uses
`total_edge_length`, the sum of all closed contour lengths, including holes.
Central width and height are the inclusive spans between the 2.5th and 97.5th
percentiles of PlantCV's one-pixel column and row histograms, respectively.
Empty masks have zero area, central spans, and perimeter. Solidity is evaluated
only on images for which the manual mask and all three predictions are nonempty.

The first group pools all generalization images. The remaining groups
split by species and camera/tray type, with all views of a species on the same page. Each row gives the
eligible image count and pairs MAE with normalized MAE for each method. The lowest displayed error
for each metric is bold, including ties.

Run from the repository root, for example:

```bash
mkdir -p outputs/tables
uv run --locked python evaluation/S1_segmentation_accuracy.py --results-csv outputs/tables/supplement_results.csv > outputs/tables/S1.tex
uv run --locked python evaluation/S2_testing_accuracy_by_species_modality.py > outputs/tables/S2.tex
uv run --locked python evaluation/S3_generalization_accuracy_by_species_modality.py > outputs/tables/S3.tex
uv run --locked python evaluation/S4_effect_of_pretraining.py > outputs/tables/S4.tex
uv run --locked python evaluation/S5_effect_of_overlapping_inference.py > outputs/tables/S5.tex
uv run --locked python evaluation/S6_inference_time.py > outputs/tables/S6.tex
uv run --locked python evaluation/S7_threshold_accuracy.py > outputs/tables/S7.tex
```

To recompute the phenotype measurements, pass `--recompute` to
`evaluation/S8_phenotype_errors.py`. This requires the private full-resolution
Boolean manual masks in
`data/masks/<modality-species>/*.memmap` and the predicted PNGs in
`outputs/masks/model-<run>_tile-448_inference-<mode>/generalization/<modality-species>/`.
The generator pairs masks with split metadata, verifies each model's image-level
Dice against its metrics CSV, and writes five analysis CSVs to `outputs/phenotypes/`.
Without `--recompute`, S8 reads the committed PlantCV summary. If the summary is
missing or uses a legacy measurement method, S8 attempts to recompute it from
private masks.
Use `--output-dir` to choose a different CSV directory for S8.

The CSV option exports overall and species/modality statistics for every trained
configuration and the threshold baseline on train, validation, test, and
generalization splits, including exhaustive classical results. It records image
counts, source files, units, population SD (`ddof=0`), and validation-selection
flags. Export paths are relative to the working directory; input paths are
relative to the repository. The original image-level CSVs remain the source data.

All images are weighted equally. Input identifiers must be unique and match the
split metadata exactly. S4/S5 align by species, modality, and filename before
computing differences; reported SDs describe paired image-level differences in
percentage points. S1 bolds the four Hann validation-selected rows; S2–S3 mark
those configurations with a dagger. These marks do not identify test/generalization
winners. Initializations are
adjacent within each configuration. S2 repeats overall scores across modality
panels; S3 repeats them across species panels and reports only observed modalities.
Arabidopsis and pennycress have only RGB2. S6 reports each measured run separately,
including both initializations, and groups rhizotron views with their RGB1/RGB2
modality. Source filenames are recorded in the machine-readable CSV export.

The LaTeX uses `xcolor` with the `table` option, `graphicx`, `multirow`, `geometry`,
`pdflscape`, and `caption` (or `subcaption`) for continued tables. These are
already loaded by the supplement. Landscape fragments save and restore the
current portrait margins. Before S1, the manuscript sets supplemental numbering:

```latex
\clearpage
\setcounter{table}{0}
\renewcommand{\thetable}{S\arabic{table}}
```

The manuscript still supplies the document preamble, figures and title page.
The evaluation scripts do not edit it automatically. Legacy underscore-prefixed
scripts are kept locally in the Git-ignored `scratch/` directory.
