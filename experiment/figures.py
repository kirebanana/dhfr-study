"""Figures for the notebook, drawn from the current run's cohort and results."""
import matplotlib.pyplot as plt
import pandas as pd


TEAL = "#176c70"
INK = "#293b50"
PALE = "#c6d3e1"
SPLIT_LABELS = ["Keep homologs together\n(main test)", "Split variants at random\n(comparison)"]
MODELS = {
    "training_mean": "Training mean",
    "nearest_parent": "Nearest homolog",
    "ridge_descriptors": "Ridge: simple features",
    "ridge_descriptors_plus_esm2": "Ridge: + ESM-2 8M",
    "ridge_descriptors_plus_esm2_35m": "Ridge: + ESM-2 35M",
    "ridge_descriptors_plus_carp_38m": "Ridge: + CARP 38M",
}
MLP_LABELS = {
    "mlp_descriptors": "MLP: simple features",
    "mlp_descriptors_plus_esm2_35m": "MLP: features + ESM-2 35M",
}


def save(fig, path):
    for ax in fig.axes:
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(PALE)
        ax.tick_params(axis="y", length=0, pad=7)
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def split_coverage(work, out):
    data = pd.read_csv(work / "cohort.csv", usecols=["parent", "group_fold", "random_fold"])
    fig, ax = plt.subplots(figsize=(8.2, 2.4), layout="constrained")
    for row, split in enumerate(["group_fold", "random_fold"]):
        # A parent in multiple folds supplies training variants whenever it is tested.
        shared = data.groupby("parent")[split].transform("nunique").gt(1).sum()
        pct = 100 * shared / len(data)
        ax.barh(row, pct, height=.55, color=TEAL)
        ax.annotate(f"{pct:.1f}%  ({shared:,} of {len(data):,})", (2, row),
                     ha="left", va="center", weight="bold", color="white" if pct > 50 else INK)
    ax.set_yticks([0, 1], SPLIT_LABELS)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set(xlim=(0, 100), ylim=(1.6, -.6))
    ax.set_title("Test variants whose homolog was also in training", loc="left", weight="bold", color=INK)
    return save(fig, out / "split_coverage.png")


def split_comparison(table, out):
    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    errors = table.set_index("split").loc[["group_fold", "random_fold"], "homolog_mae"]
    bars = ax.barh(range(len(errors)), errors, height=.55, color=[TEAL, "#64829a"])
    ax.bar_label(bars, fmt="%.3f", padding=6, weight="bold", color=INK)
    ax.set_yticks(range(len(errors)), SPLIT_LABELS)
    ax.set(xlim=(0, errors.max() * 1.18), ylim=(1.6, -.6),
           xlabel="Average prediction error (MAE) · Lower is better")
    ax.set_title("Same method, different train/test split", loc="left", weight="bold", color=INK)
    return save(fig, out / "split_comparison.png")


def prediction_and_ranking(out):
    errors = pd.read_csv(out / "summary.csv", index_col="model")
    ranks = pd.read_csv(out / "within_homolog_ranking.csv", index_col="model")
    models = {
        "ridge_descriptors": "Simple features only",
        "ridge_descriptors_plus_esm2_35m_parent": "+ Homolog embedding",
        "ridge_descriptors_plus_esm2_35m": "+ Variant embedding",
    }
    fig, (mae, rank) = plt.subplots(1, 2, sharey=True, figsize=(9.2, 2.5), layout="constrained")
    scores = errors.loc[list(models), "homolog_mae"]
    bars = mae.barh(range(len(scores)), scores, height=.55, color=[PALE, TEAL, TEAL])
    mae.bar_label(bars, fmt="%.3f", padding=5, color=INK, weight="bold")
    mae.set_yticks(range(len(models)), models.values())
    mae.set(xlim=(0, scores.max() * 1.21), ylim=(len(models) - .4, -.6),
            xlabel="Average error (MAE) · Lower is better")
    mae.set_title("A. How close are the scores?", loc="left", weight="bold", color=INK)

    rank.axvline(0, color=PALE, lw=1.5, zorder=1)
    for row, model in enumerate(models):
        rho = ranks.at[model, "mean_within_homolog_spearman"]
        rank.scatter(rho, row, s=44, color=TEAL, zorder=3)
        rank.annotate(f"{rho:.3f}", (rho, row), xytext=(10, 0),
                      textcoords="offset points", va="center", color=INK, weight="bold")
    rank.set_xticks([-1, 0, 1], ["−1\nReverse order", "0\nNo trend", "+1\nSame order"])
    rank.set(xlim=(-1.05, 1.05), xlabel="Average rank agreement (Spearman)")
    rank.set_title("B. Is the order right?", loc="left", weight="bold", color=INK)
    return save(fig, out / "prediction_and_ranking.png")


def embedding_gains(out):
    errors = pd.read_csv(out / "summary.csv", index_col="model").homolog_mae
    models = {
        "ridge_descriptors_plus_esm2_35m": "ESM-2 35M",
        "ridge_descriptors_plus_carp_38m": "CARP 38M",
        "ridge_descriptors_plus_esm2": "ESM-2 8M",
    }
    baseline = errors.at["ridge_descriptors"]
    gains = 100 * (baseline - errors.loc[list(models)]) / baseline
    fig, ax = plt.subplots(figsize=(7, 2.2), layout="constrained")
    bars = ax.barh(range(len(models)), gains, height=.52, color=TEAL)
    ax.bar_label(bars, fmt="%.1f%%", padding=6, color=INK, weight="bold")
    ax.set_yticks(range(len(models)), models.values())
    ax.set(xticks=[], xlim=(0, gains.max() * 1.18), ylim=(len(models) - .4, -.6))
    ax.set_title("Drop in average error after adding a variant embedding",
                 loc="left", weight="bold", color=INK)
    return save(fig, out / "embedding_gains.png")
