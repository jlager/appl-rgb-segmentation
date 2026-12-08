"""S8: errors in PlantCV phenotype measurements on the generalization set.

Recompute from masks with: uv run python evaluation/S8_phenotype_errors.py --recompute
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import helper_functions as helpers
import config


TITLE = 'Phenotype accuracy by species and modality'
CAPTION = (
    'Perimeter is PlantCV total edge length. '
    r'For each of the five traits, paired columns report mean absolute error (MAE) against manual masks and normalized MAE (\%). '
    r'$n$ is the number of eligible images. RGB1 and RGB2 denote side and top views, respectively.'
    ' For each trait, the lowest displayed MAE and normalized MAE across methods are shown in bold, including ties.'
)
DISPLAYED_TRAITS = {
    'projected_area_px2': 'Projected area (px$^2$)',
    'central_width_px': 'Central width (px)',
    'central_vertical_span_px': 'Central height (px)',
    'solidity': 'Solidity',
    'perimeter_px': 'Perimeter (px)',
}


RUNS = {
    "threshold": (("Threshold", "threshold", 448, None), "none"),
    "unet": (("U-Net", "resnet50", 448, "pretrained"), "hann"),
    "vit": (("ViT", "vit_base_patch8_224", 448, "pretrained"), "hann"),
}


TRAITS = ("width_px", "vertical_span_px", "central_width_px", "central_vertical_span_px",
          "hull_area_px2", "solidity", "perimeter_px", "eccentricity", "orientation_deg")


def central_span(counts):
    cumulative = counts.cumsum()
    # Empirical inverse CDF of foreground-pixel coordinates.
    ends = np.searchsorted(cumulative, np.ceil(cumulative[-1] * np.array([0.025, 0.975])))
    return ends[1] - ends[0] + 1


def measure_shape(mask):
    from plantcv import plantcv as pcv

    pcv.outputs.clear()
    pcv.analyze.size(img=mask, labeled_mask=mask, label="plant")
    obs = pcv.outputs.observations["plant_1"]
    # Empty masks have undefined solidity and ellipse traits in the validation.
    occupied = mask.any()
    traits = {
        "px": int(obs["area"]["value"]),
        "width_px": obs["width"]["value"],
        "vertical_span_px": obs["height"]["value"],
        "hull_area_px2": obs["convex_hull_area"]["value"],
        "solidity": obs["solidity"]["value"] if occupied else np.nan,
        "perimeter_px": obs["total_edge_length"]["value"],
        "eccentricity": obs["ellipse_eccentricity"]["value"] if occupied else np.nan,
        # Convert the fitted ellipse angle to its major-axis direction.
        "orientation_deg": (obs["ellipse_angle"]["value"] + 90) % 180 if occupied else np.nan,
    }
    for direction, axis, trait in (("across", "x", "central_width_px"),
                                   ("down", "y", "central_vertical_span_px")):
        if occupied:
            pcv.analyze.distribution(mask, direction=direction, bin_size=1, label="plant")
            counts = pcv.outputs.observations["plant_1"][f"{axis}_frequencies"]["value"]
            traits[trait] = central_span(np.asarray(counts))
        else:
            traits[trait] = 0
    return traits


def pair_masks(split, manual_root):
    """Use the split names and discover legacy stems only for missing groups."""
    paths = []
    missing = set()
    for species, modality, name in split.index:
        subdir = f"{modality}-{species}"
        path = Path(subdir, name).with_suffix(config.DATA_EXT)
        if (manual_root / path).is_file():
            paths.append((path, split.loc[[(species, modality, name)]]))
        elif (species, modality) in {("arabidopsis", "rgb2"), ("pennycress", "rgb2")}:
            missing.add((species, modality, name))
        else:
            raise FileNotFoundError(manual_root / path)

    legacy = split.loc[sorted(missing)]
    for (species, modality), group in legacy.groupby(level=helpers.KEYS[:2]):
        subdir = f"{modality}-{species}"
        parts = group.index.get_level_values("File Name").str.split("__")
        for file in sorted((manual_root / subdir).glob(f"*{config.DATA_EXT}")):
            if "__" in file.stem:
                continue
            exp, _, round_id = file.stem.split("_", 2)
            candidates = group[(parts.str[0] == exp.removesuffix(".0")) &
                               (parts.str[3] == round_id.removesuffix(".0"))]
            if len(candidates):
                paths.append((file.relative_to(manual_root), candidates))
    return paths


def measure_pair(pair, manual_root, pred_roots):
    path, candidates = pair
    file = manual_root / path
    species, modality, _ = candidates.index[0]
    shape = ((config.RGB1_HEIGHT, config.RGB1_WIDTH) if modality.startswith("rgb1")
             else (config.RGB2_HEIGHT, config.RGB2_WIDTH))
    dtype = np.dtype(config.MASK_DTYPE)
    if file.stat().st_size != shape[0] * shape[1] * dtype.itemsize:
        raise ValueError(f"Invalid manual mask size: {file}")
    manual = np.memmap(file, dtype=dtype, mode="r", shape=shape)
    manual_shape = measure_shape(manual.view(np.uint8))
    area = manual_shape.pop("px")
    manual_count = np.count_nonzero(manual)
    row = {"Species": species, "Modality": modality,
           "manual_file": file.relative_to(helpers.ROOT).as_posix(), "manual_px": area}
    traits = {f"manual_{key}": value for key, value in manual_shape.items()}
    for model, root in pred_roots.items():
        pred_file = root / path.with_suffix(config.MASK_EXT)
        if not pred_file.is_file():
            raise FileNotFoundError(pred_file)
        image = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != shape:
            raise ValueError(f"Invalid {model} mask: {pred_file}")
        pred = image > 127
        pred_shape = measure_shape(pred.view(np.uint8))
        count = pred_shape.pop("px")
        for key, value in pred_shape.items():
            traits[f"{model}_{key}"] = value
        dice = (2 * np.count_nonzero(pred & manual) + 1e-6) / (np.count_nonzero(pred) + manual_count + 1e-6)
        col = f"{model}_dice"
        candidates = candidates[np.isclose(candidates[col], dice, atol=1e-8, rtol=0)]
        row[col] = dice
        row[f"{model}_px"] = count
        row[f"{model}_abs_error_px"] = abs(count - area)
    if len(candidates) != 1:
        raise ValueError(f"{len(candidates)} matching image keys for {path}")
    row["File Name"] = candidates.index[0][2]
    return row, traits


def measure_masks(out):
    metadata = helpers.metadata_index("generalization").to_frame(index=False)
    split = metadata.set_index(helpers.KEYS, verify_integrity=True)
    if len(split) != 1000:
        raise ValueError("Expected 1,000 unique generalization images")

    manual_root = helpers.ROOT / config.MASK_DIR
    pred_roots = {}
    for model, (configuration, mode) in RUNS.items():
        split[f"{model}_dice"] = helpers.load(configuration, "generalization", mode).Dice
        _, backbone, tile, initialization = configuration
        run = f"{backbone}_{initialization}" if initialization else backbone
        pred_roots[model] = helpers.ROOT / config.PRED_MASK_DIR.format(run, tile, mode) / "generalization"

    paths = pair_masks(split, manual_root)
    if len(paths) != len(split):
        raise ValueError(f"Found {len(paths)} manual masks for {len(split)} split images")
    # PlantCV stores observations globally, so each worker needs its own process.
    worker = partial(measure_pair, manual_root=manual_root, pred_roots=pred_roots)
    with ProcessPoolExecutor(max_workers=4, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        area_rows, shape_rows = zip(*pool.map(worker, paths))
    results = pd.DataFrame(area_rows)
    if (not results.manual_file.is_unique or len(results) != len(split)
            or len(results.set_index(helpers.KEYS, verify_integrity=True).index.symmetric_difference(split.index))):
        raise ValueError("Manual masks must pair one-to-one with images")
    results["vit_minus_unet_abs_error_px"] = results.vit_abs_error_px - results.unet_abs_error_px
    summaries = []
    for (species, modality), group in [(("All", "All"), results), *results.groupby(helpers.KEYS[:2])]:
        delta = group.vit_minus_unet_abs_error_px
        summary = dict(species=species, modality=modality, images=len(group))
        for model in RUNS:
            summary[f"{model}_mae_px"] = group[f"{model}_abs_error_px"].mean()
        summary.update(mean_paired_difference_px=delta.mean(), vit_closer=(delta < 0).sum(),
                       unet_closer=(delta > 0).sum(), ties=(delta == 0).sum())
        summaries.append(summary)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "area_per_image.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "area_summary.csv", index=False)
    shapes = pd.concat([results[helpers.KEYS], pd.DataFrame(shape_rows)], axis=1)
    metadata.merge(shapes, on=helpers.KEYS, validate="one_to_one").to_csv(out / "shape_per_image.csv", index=False)


def summarize_errors(folder):
    """Write shape diagnostics and return the MAE table from the same per-image errors."""
    data = helpers.load_phenotypes(folder)
    shape_rows = []
    rows = []
    for (species, modality), group in [(("All", "All"), data), *data.groupby(helpers.KEYS[:2])]:
        for trait in ("projected_area_px2", *TRAITS):
            raw = helpers.phenotype_values(group, trait)
            values = raw.dropna()
            errors = values[list(RUNS)].sub(values.manual, axis=0).abs()
            scale_name = "manual_IQR"
            scale = values.manual.quantile(.75) - values.manual.quantile(.25)
            if trait == "orientation_deg":
                errors = np.minimum(errors, 180 - errors)
                scale_name, scale = "maximum_axial_error", 90.
            mae = errors.mean()
            row = dict(species=species, modality=modality, trait=trait,
                       images=len(group), common_n=len(values),
                       normalization=scale_name, denominator=scale)
            for model in RUNS:
                row[f"{model}_mae"] = mae[model]
                row[f"{model}_normalized_mae_pct"] = 100 * mae[model] / scale if scale > 0 else np.nan
            rows.append(row)
            if trait != "projected_area_px2":
                shape = dict(species=species, modality=modality, trait=trait, images=len(group), common_n=len(values))
                for model in RUNS:
                    shape[f"{model}_mae"] = mae[model]
                    shape[f"{model}_median_ae"] = errors[model].median()
                    shape[f"{model}_undefined"] = raw[model].isna().sum()
                shape["manual_undefined"] = raw.manual.isna().sum()
                shape["vit_closer"] = (errors.vit < errors.unet).sum()
                shape["unet_closer"] = (errors.unet < errors.vit).sum()
                shape_rows.append(shape)
    pd.DataFrame(shape_rows).to_csv(folder / "shape_summary.csv", index=False)
    return pd.DataFrame(rows)


def bold_lowest(scores):
    values = [float(score.replace(',', '')) for score in scores]
    best = min(values)
    return [rf'\textbf{{{score}}}' if value == best else score
            for score, value in zip(scores, values)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true',
                        help='Rebuild the five phenotype CSVs from full-resolution masks.')
    parser.add_argument('--output-dir', type=Path, default=helpers.ROOT / 'outputs/phenotypes',
                        help='Directory for cached or recomputed phenotype CSVs.')
    args = parser.parse_args()
    folder = args.output_dir
    summary_path = folder / 'phenotype_errors.csv'
    data = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    if args.recompute or not helpers.is_plantcv_summary(data):
        measure_masks(folder)
        data = summarize_errors(folder)
        data["measurement_method"] = helpers.PHENOTYPE_METHOD
        data.to_csv(summary_path, index=False)
    headers = [r'\shortstack{Species\\Modality}', 'Trait', '$n$']
    for name in ('Threshold', 'U-Net', 'ViT'):
        for metric in ('MAE', r'Norm. MAE (\%)'):
            headers.append(rf'\shortstack{{{name}\\{metric}}}')
    # Keep all modalities of each species on the same page.
    page_groups = [
        [('All', 'All'), ('arabidopsis', 'rgb2'), ('pennycress', 'rgb2'),
         ('eucalyptus', 'rgb1'), ('eucalyptus', 'rgb2')],
        [('soybean', 'rgb1'), ('soybean', 'rgb2'), ('sorghum', 'rgb1'), ('sorghum', 'rgb2'),
         ('sorghum', 'rgb1-rhizo'), ('sorghum', 'rgb2-rhizo')],
    ]
    grouped = data.groupby(['species', 'modality'])
    if set(grouped.groups) != {key for page in page_groups for key in page}:
        raise ValueError('Expected the overall panel and ten species/modality groups')
    for page_index, page in enumerate(page_groups):
        print(r'\begin{table}[!ht]\centering')
        if page_index:
            print(r'\ContinuedFloat')
            print(rf'\caption{{\textbf{{{TITLE} (continued).}} Column definitions are given on the first page of this table.}}')
        else:
            print(rf'\caption{{\textbf{{{TITLE}.}} {CAPTION}}}\label{{tab:s8}}')
        print(r'\small\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.32}')
        print(r'\begin{tabular}{clrcccccc}')
        print(' & '.join(headers) + r' \\ \hline')
        for section_index, (species, modality) in enumerate(page):
            if section_index:
                print(r'\multicolumn{9}{c}{} \\')
            group = grouped.get_group((species, modality)).set_index('trait', verify_integrity=True)
            if set(group.index) != {'projected_area_px2', *TRAITS}:
                raise ValueError(f'Incomplete trait panel: {species}, {modality}')
            lines = ('All species', 'All views') if species == 'All' else (species.capitalize(), modality.upper())
            heading = r'\\'.join(lines)
            for index, (trait, label) in enumerate(DISPLAYED_TRAITS.items()):
                row = group.loc[trait]
                group_cell = r'\cellcolor{white}'
                # Draw the spanning label last so later row shading cannot cover it.
                if index == len(DISPLAYED_TRAITS) - 1:
                    group_cell += rf'\multirow{{-{len(DISPLAYED_TRAITS)}}}{{*}}{{\rotatebox{{90}}{{\bfseries\shortstack{{{heading}}}}}}}'
                cells = [group_cell, label, str(int(row.common_n))]
                raw = bold_lowest([helpers.format_phenotype_mae(trait, row[f"{model}_mae"]) for model in RUNS])
                normalized = bold_lowest([f'{row[f"{model}_normalized_mae_pct"]:.1f}' for model in RUNS])
                for pair in zip(raw, normalized):
                    cells.extend(pair)
                if index % 2 == 0:
                    print(r'\rowcolor{gray!15}')
                print(' & '.join(cells) + r' \\')
        print(r'\end{tabular}')
        print(r'\end{table}\clearpage')


if __name__ == '__main__':
    main()
