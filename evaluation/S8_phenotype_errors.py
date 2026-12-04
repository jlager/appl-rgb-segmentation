"""S8: errors in image-derived phenotype measurements on the generalization set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import helper_functions as helpers
import config


TITLE = 'Phenotype accuracy by species and modality'
CAPTION = (
    r'For each of the five traits, paired columns report mean absolute error (MAE) against manual masks and normalized MAE (\%). '
    r'$n$ is the number of eligible images. RGB1 and RGB2 denote side and top views, respectively.'
    ' For each trait, the lowest displayed MAE and normalized MAE across methods are bold, including ties.'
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
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return dict(zip(TRAITS, [0, 0, 0, 0, 0, np.nan, 0, np.nan, np.nan]))
    crop = mask[y:y+h, x:x+w]
    rows = crop.sum(axis=1, dtype=np.int64)
    cols = crop.sum(axis=0, dtype=np.int64)
    # Only the leftmost and rightmost pixel in an occupied row can extend the hull.
    ys = np.flatnonzero(rows)
    left = crop.argmax(axis=1)[ys]
    right = w - 1 - crop[:, ::-1].argmax(axis=1)[ys]
    points = np.column_stack((np.r_[left, right], np.tile(ys, 2))).astype(np.int32)
    hull = cv2.convexHull(points).reshape(-1, 2)
    corners = np.concatenate([hull + np.int32(offset) for offset in [(0, 0), (1, 0), (0, 1), (1, 1)]])
    hull_area = cv2.contourArea(cv2.convexHull(corners))
    perimeter = (np.count_nonzero(crop[1:] != crop[:-1]) + np.count_nonzero(crop[:, 1:] != crop[:, :-1])
                 + int(rows[0] + rows[-1] + cols[0] + cols[-1]))
    m = cv2.moments(crop, binaryImage=True)
    diff = m["mu20"] - m["mu02"]
    gap = np.hypot(diff, 2 * m["mu11"])
    total = m["mu20"] + m["mu02"]
    eccentricity = np.sqrt(min(1., 2 * gap / (total + gap))) if total > 0 else np.nan
    angle = np.degrees(np.arctan2(2 * m["mu11"], diff)) / 2 % 180 if gap > 1e-10 * total else np.nan
    return dict(zip(TRAITS, [w, h, central_span(cols), central_span(rows), hull_area,
                             rows.sum() / hull_area, perimeter, eccentricity, angle]))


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

    def measure_pair(pair):
        path, candidates = pair
        file = manual_root / path
        species, modality, _ = candidates.index[0]
        shape = ((config.RGB1_HEIGHT, config.RGB1_WIDTH) if modality.startswith("rgb1")
                 else (config.RGB2_HEIGHT, config.RGB2_WIDTH))
        dtype = np.dtype(config.MASK_DTYPE)
        if file.stat().st_size != shape[0] * shape[1] * dtype.itemsize:
            raise ValueError(f"Invalid manual mask size: {file}")
        manual = np.memmap(file, dtype=dtype, mode="r", shape=shape)
        area = int(np.count_nonzero(manual))
        row = {"Species": species, "Modality": modality,
               "manual_file": file.relative_to(helpers.ROOT).as_posix(), "manual_px": area}
        traits = {f"manual_{key}": value for key, value in measure_shape(manual.view(np.uint8)).items()}
        for model, root in pred_roots.items():
            pred_file = root / path.with_suffix(config.MASK_EXT)
            if not pred_file.is_file():
                raise FileNotFoundError(pred_file)
            image = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != shape:
                raise ValueError(f"Invalid {model} mask: {pred_file}")
            pred = image > 127
            for key, value in measure_shape(pred.view(np.uint8)).items():
                traits[f"{model}_{key}"] = value
            count = int(np.count_nonzero(pred))
            dice = (2 * np.count_nonzero(pred & manual) + 1e-6) / (count + area + 1e-6)
            col = f"{model}_dice"
            candidates = candidates[np.isclose(candidates[col], dice, atol=1e-8, rtol=0)]
            row[col] = dice
            row[f"{model}_px"] = count
            row[f"{model}_abs_error_px"] = abs(count - area)
        if len(candidates) != 1:
            raise ValueError(f"{len(candidates)} matching image keys for {path}")
        row["File Name"] = candidates.index[0][2]
        return row, traits

    paths = pair_masks(split, manual_root)
    if len(paths) != len(split):
        raise ValueError(f"Found {len(paths)} manual masks for {len(split)} split images")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        area_rows, shape_rows = zip(*pool.map(measure_pair, paths))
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
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "area_summary.csv", index=False)
    shapes = pd.concat([results[helpers.KEYS], pd.DataFrame(shape_rows)], axis=1)
    return metadata.merge(shapes, on=helpers.KEYS, validate="one_to_one")


def write_shape_summary(data, out):
    summaries = []
    for (species, modality), group in [(("All", "All"), data), *data.groupby(helpers.KEYS[:2])]:
        for trait in TRAITS:
            vals = group[[f"{m}_{trait}" for m in ("manual", *RUNS)]].copy()
            vals.columns = ["manual", *RUNS]
            valid = vals.notna()
            diff = vals.dropna().drop(columns="manual").sub(vals.dropna().manual, axis=0).abs()
            if trait == "orientation_deg":
                diff = np.minimum(diff, 180 - diff)
            result = dict(species=species, modality=modality, trait=trait, images=len(group), common_n=len(diff))
            for method in RUNS:
                result[f"{method}_mae"] = diff[method].mean()
                result[f"{method}_median_ae"] = diff[method].median()
                result[f"{method}_undefined"] = int((~valid[method]).sum())
            result["manual_undefined"] = int((~valid.manual).sum())
            result["vit_closer"] = int((diff.vit < diff.unet).sum())
            result["unet_closer"] = int((diff.unet < diff.vit).sum())
            summaries.append(result)
    data.to_csv(out / "shape_per_image.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "shape_summary.csv", index=False)


def summarize_errors(folder):
    sources = ["manual", *RUNS]
    area = pd.read_csv(folder / "area_per_image.csv")
    shape = pd.read_csv(folder / "shape_per_image.csv")
    area = area[helpers.KEYS + [f"{s}_px" for s in sources]].rename(
        columns={f"{s}_px": f"{s}_projected_area_px2" for s in sources})
    data = shape.merge(area, on=helpers.KEYS, how="outer", validate="one_to_one", indicator=True)
    if len(data) != 1000 or not data["_merge"].eq("both").all():
        raise ValueError("Area and shape inputs must cover the same 1,000 images")

    rows = []
    for (species, modality), group in [(("All", "All"), data), *data.groupby(helpers.KEYS[:2])]:
        for trait in ("projected_area_px2", *TRAITS):
            values = group[[f"{s}_{trait}" for s in sources]].dropna()
            values.columns = sources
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
    return pd.DataFrame(rows)


def format_mae(row, model):
    mae = row[f'{model}_mae']
    decimals = 1
    if row.name in ('solidity', 'eccentricity'):
        decimals = 3
    elif mae >= 1000:
        decimals = 0
    return f"{mae:,.{decimals}f}"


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
    if args.recompute or not summary_path.exists():
        shapes = measure_masks(folder)
        write_shape_summary(shapes, folder)
        summarize_errors(folder).to_csv(summary_path, index=False)
    data = pd.read_csv(summary_path)
    models = ('threshold', 'unet', 'vit')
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
                raw = bold_lowest([format_mae(row, model) for model in models])
                normalized = bold_lowest([f'{row[f"{model}_normalized_mae_pct"]:.1f}' for model in models])
                for pair in zip(raw, normalized):
                    cells.extend(pair)
                if index % 2 == 0:
                    print(r'\rowcolor{gray!15}')
                print(' & '.join(cells) + r' \\')
        print(r'\end{tabular}')
        print(r'\end{table}\clearpage')


if __name__ == '__main__':
    main()
