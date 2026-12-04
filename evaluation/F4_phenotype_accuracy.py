"""Generate manuscript Figure 4 from the per-image phenotype measurements."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from helper_functions import KEYS, ROOT


DATA = ROOT / "outputs" / "phenotypes"
FIGURES = ROOT / "outputs" / "figures"
MODELS = {"threshold": "Threshold", "unet": "Pretrained U-Net", "vit": "Pretrained ViT"}
SPECIES_COLORS = {
    "arabidopsis": "#0072B2",
    "eucalyptus": "#D55E00",
    "pennycress": "#CC79A7",
    "sorghum": "#009E73",
    "soybean": "#E69F00",
}
TRAITS = {
    "projected_area_px2": ("Projected area (px²)", [0, 1e6, 2e6, 3e6, 4e6]),
    "central_width_px": ("Central width (px)", [0, 1000, 2000, 3000, 4000]),
    "central_vertical_span_px": ("Central height (px)", [0, 2000, 4000, 6000]),
    "solidity": ("Solidity", [0, 0.25, 0.5, 0.75, 1]),
    "perimeter_px": ("Perimeter (px)", [0, 100000, 200000]),
}


def tick_label(value, position):
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def main():
    area = pd.read_csv(DATA / "area_per_image.csv")
    shape = pd.read_csv(DATA / "shape_per_image.csv")
    sources = ["manual", *MODELS]
    area_cols = {f"{s}_px": f"{s}_projected_area_px2" for s in sources}
    data = shape.merge(area[KEYS + list(area_cols)].rename(columns=area_cols),
                       on=KEYS, validate="one_to_one")
    assert len(data) == len(shape) == len(area) == 1000
    assert set(data["Species"]) == set(SPECIES_COLORS)
    # Interleave species so one species is not always drawn over the others.
    data = data.sample(frac=1, random_state=42)
    colors = data["Species"].map(SPECIES_COLORS)
    summary = pd.read_csv(DATA / "phenotype_errors.csv")
    pooled = summary.query("species == 'All' and modality == 'All'").set_index("trait")

    fig, axes = plt.subplots(3, 5, figsize=(12, 7.6), sharex="col", sharey="col")
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.14, top=0.94,
                        wspace=0.27, hspace=0.12)
    for col, (trait, (label, ticks)) in enumerate(TRAITS.items()):
        values = data[[f"{s}_{trait}" for s in sources]].dropna()
        values.columns = sources
        assert len(values) == pooled.loc[trait, "common_n"]
        upper = max(values.to_numpy().max(), ticks[-1])
        pad = upper * 0.035
        axes[0, col].set_title(label, fontsize=10.5, weight="semibold", pad=8)
        for row, (model, title) in enumerate(MODELS.items()):
            ax = axes[row, col]
            mae = (values[model] - values.manual).abs().mean()
            np.testing.assert_allclose(mae, pooled.loc[trait, f"{model}_mae"])
            mae_text = f"{mae:.3f}" if trait == "solidity" else (
                f"{mae:,.0f}" if mae >= 1000 else f"{mae:,.1f}")
            ax.set_axisbelow(True)
            ax.grid(color="#e3e7e9", linewidth=0.55)
            ax.scatter(values[model], values.manual, s=7, c=colors.loc[values.index],
                       alpha=0.68, linewidths=0, rasterized=True)
            ax.plot([0, upper], [0, upper], color="#494949",
                    linestyle=(0, (4, 3)), linewidth=0.85)
            ax.set(xlim=(-pad, upper + pad), ylim=(-pad, upper + pad),
                   aspect="equal", xticks=ticks, yticks=ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(tick_label))
            ax.yaxis.set_major_formatter(FuncFormatter(tick_label))
            ax.tick_params(labelsize=8, length=2.5, width=0.6, color="#8b979c")
            for spine in ax.spines.values():
                spine.set_color("#a1aaad")
                spine.set_linewidth(0.6)
            ax.text(0.045, 0.945, f"MAE {mae_text}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5))
            if col == 0:
                ax.set_ylabel(title, fontsize=10.5, weight="semibold", labelpad=7)
    fig.supylabel("Actual (ground truth mask)", x=0.015, fontsize=12)
    fig.supxlabel("Predicted (predicted mask)", y=0.071, fontsize=12)
    handles = [Line2D([], [], marker="o", linestyle="none", color=color,
                      markersize=6, label=species.capitalize())
               for species, color in SPECIES_COLORS.items()]
    for ax in axes[:, 0]:
        ax.legend(handles=handles, loc="lower right", fontsize=7,
                  frameon=False, handlelength=0.9, handletextpad=0.35,
                  labelspacing=0.22, markerscale=0.8)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"F4_phenotype_accuracy.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
