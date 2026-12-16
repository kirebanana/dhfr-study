"""Evaluate retrospective predictors using the frozen folds."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

if __package__:
    from . import mlp
    from .figures import split_comparison
else:
    import mlp
    from figures import split_comparison


AA = "ACDEFGHIKLMNPQRSTVWY"
HYDRO = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                      1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1}
ALPHAS = (0.1, 1, 10, 100, 1000, 10_000, 100_000)
DIAGNOSTIC_ALPHA = 10
DESCRIPTORS = "ridge_descriptors"
EMBEDDINGS = "ridge_descriptors_plus_esm2"
ESM35 = "ridge_descriptors_plus_esm2_35m"
ESM35_PARENT = "ridge_descriptors_plus_esm2_35m_parent"
EXTRA_EMBEDDINGS = {
    ESM35: ("embeddings_esm35.npz", 480, "facebook/esm2_t12_35M_UR50D"),
    "ridge_descriptors_plus_carp_38m": ("embeddings_carp38.npz", 1024, "carp_38M"),
}
MIN_RANK_VARIANTS = 5
MLP_INPUTS = {"mlp_descriptors": DESCRIPTORS, "mlp_descriptors_plus_esm2_35m": ESM35}
MLP_PAIRS = [
    *MLP_INPUTS.items(),
    ("mlp_descriptors_plus_esm2_35m", "mlp_descriptors"),
]
ABLATION_PAIRS = [(ESM35_PARENT, DESCRIPTORS), (ESM35, ESM35_PARENT)]


def descriptors(data):
    rows = []
    for row in data.itertuples(index=False):
        changes = [(a, b) for a, b in zip(row.parent_sequence, row.sequence) if a != b]
        counts = Counter(row.parent_sequence)
        length = len(row.parent_sequence)
        rows.append([
            len(changes),
            sum(CHARGE.get(b, 0) - CHARGE.get(a, 0) for a, b in changes),
            sum(HYDRO[b] - HYDRO[a] for a, b in changes),
            length,
            *(counts[a] / length for a in AA),
        ])
    return np.asarray(rows)


def nearest_parent_similarities(data):
    parents = data.drop_duplicates("parent").set_index("parent").parent_sequence.sort_index()
    kmers = [a + b for a, b in product(AA, repeat=2)]
    profiles = []
    for seq in parents:
        counts = Counter(a + b for a, b in zip(seq, seq[1:]))
        profile = np.asarray([counts[kmer] for kmer in kmers], dtype=float)
        profiles.append(profile / np.linalg.norm(profile))
    values = np.asarray(profiles)
    return pd.DataFrame(values @ values.T, index=parents.index, columns=parents.index)


def nearest(train, test, similarity):
    means = train.groupby("parent", sort=True).fitness.mean()
    closest = similarity.loc[test.parent.unique(), means.index].idxmax(axis=1)
    return test.parent.map(closest.map(means)).to_numpy()


def ridge_predict(features, target, train, test, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="cholesky"))
    return model.fit(features[train], target[train]).predict(features[test])


def homolog_errors(errors, parents):
    return pd.Series(errors).groupby(np.asarray(parents)).mean()


def inner_splits(train, groups):
    splits = list(GroupKFold(4).split(train, groups=groups[train]))
    for inner_train, validation in splits:
        assert set(groups[train[inner_train]]).isdisjoint(groups[train[validation]])
    return splits


def choose_alpha(features, target, train, parents, splits):
    def score(alpha):
        errors = np.empty(len(train))
        for inner_train, validation in splits:
            prediction = ridge_predict(features, target, train[inner_train],
                                       train[validation], alpha)
            errors[validation] = np.abs(prediction - target[train[validation]])
        return homolog_errors(errors, parents[train]).mean()

    return min(ALPHAS, key=score)


def spearman(a, b):
    if len(a) < 2 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return np.nan
    return float(spearmanr(a, b).statistic)


def load_features(work, cohort, data):
    features = {DESCRIPTORS: descriptors(data)}
    checkpoints = {}
    files = {EMBEDDINGS: ("embeddings.npz", 320, "facebook/esm2_t6_8M_UR50D"), **EXTRA_EMBEDDINGS}
    files[ESM35_PARENT] = ("embeddings_esm35_parent.npz", *files[ESM35][1:])
    cohort_digest = hashlib.sha256(cohort.read_bytes()).hexdigest()
    for name, (filename, width, model_id) in files.items():
        with np.load(work / filename) as embeddings:
            if (embeddings["cohort_sha256"].item() != cohort_digest
                    or embeddings["model"].item() != model_id):
                raise ValueError(f"Embedding provenance mismatch: {filename}")
            values = embeddings["values"]
            assert values.shape == (len(data), width) and np.isfinite(values).all()
            features[name] = np.column_stack([features[DESCRIPTORS], values])
            checkpoints[name] = {key: embeddings[key].item()
                                 for key in ["model", "revision", "device", "torch_version",
                                             "sequence_source"]
                                 if key in embeddings}
    parent_checkpoint = checkpoints[ESM35_PARENT]
    if (parent_checkpoint.get("sequence_source") != "parent_sequence"
            or parent_checkpoint["revision"] != checkpoints[ESM35]["revision"]):
        raise ValueError("Expected a parent-sequence cache from the same ESM-2 checkpoint.")
    return features, checkpoints


def evaluate(work, results):
    results.mkdir(parents=True, exist_ok=True)
    cohort = work / "cohort.csv"
    data = pd.read_csv(cohort)
    features, checkpoints = load_features(work, cohort, data)
    target, parents, groups = (data[column].to_numpy() for column in ["fitness", "parent", "group"])
    similarity = nearest_parent_similarities(data)
    predictions = {name: np.full(len(data), np.nan)
                   for name in ["training_mean", "nearest_parent", *features, *MLP_INPUTS]}
    fold_rows, mlp_choices = [], []
    for fold in range(1, 6):
        train = np.flatnonzero(data.group_fold.ne(fold))
        test = np.flatnonzero(data.group_fold.eq(fold))
        assert set(groups[train]).isdisjoint(groups[test])
        assert set(data.sequence.iloc[train]).isdisjoint(data.sequence.iloc[test])
        splits = inner_splits(train, groups)
        scores = {
            "training_mean": (np.repeat(target[train].mean(), len(test)), None),
            "nearest_parent": (nearest(data.iloc[train], data.iloc[test], similarity), None),
        }
        for name, x in features.items():
            alpha = choose_alpha(x, target, train, parents, splits)
            scores[name] = (ridge_predict(x, target, train, test, alpha), alpha)
        for name, inputs in MLP_INPUTS.items():
            x = features[inputs]
            (penalty, epochs), validation_mae = mlp.tune_mlp(
                x, target, train, splits, lambda errors: homolog_errors(errors, parents[train]).mean(),
            )
            scores[name] = (mlp.predict_mlp(x, target, train, test, penalty, epochs), penalty)
            mlp_choices.append({"fold": fold, "model": name, "alpha": penalty, "epochs": epochs,
                                "inner_homolog_mae": validation_mae})
        for name, (predicted, alpha) in scores.items():
            predictions[name][test] = predicted
            error = np.abs(predicted - target[test])
            fold_rows.append({
                "fold": fold, "model": name, "alpha": alpha,
                "homolog_mae": homolog_errors(error, parents[test]).mean(),
                "variant_mae": error.mean(), "spearman": spearman(target[test], predicted),
            })

    summary, per_parent = [], {}
    for name, predicted in predictions.items():
        assert np.isfinite(predicted).all()
        error = np.abs(target - predicted)
        per_parent[name] = homolog_errors(error, parents)
        has_repeats = data.barcodes.ge(2).to_numpy()
        summary.append({
            "model": name, "homolog_mae": per_parent[name].mean(),
            "variant_mae": error.mean(),
            "homolog_mae_on_2plus_barcode_subset": homolog_errors(
                error[has_repeats], parents[has_repeats]).mean(),
        })

    summary = pd.DataFrame(summary)
    summary.to_csv(results / "summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(results / "fold_metrics.csv", index=False)
    pd.DataFrame(mlp_choices).to_csv(results / "mlp_settings_by_fold.csv", index=False)
    print(summary.to_string(index=False))
    config = {
        "python": platform.python_version(), "scikit_learn": version("scikit-learn"),
        "numpy": version("numpy"), "pandas": version("pandas"), "scipy": version("scipy"),
        "checkpoint": checkpoints[EMBEDDINGS], "alphas": ALPHAS, "inner_group_folds": 4,
        "torch": version("torch"), "transformers": version("transformers"),
        "split_diagnostic_fixed_alpha": DIAGNOSTIC_ALPHA, "checkpoints": checkpoints,
        "sequence_models": version("sequence-models"),
        "minimum_variants_for_within_homolog_rank": MIN_RANK_VARIANTS,
        "ablation_pairs": ABLATION_PAIRS,
        "mlp": {"inputs": MLP_INPUTS, "hidden_layer_sizes": mlp.HIDDEN,
                "activation": "relu", "solver": "adam", "loss": "squared_error",
                "learning_rate": mlp.LEARNING_RATE, "batch_size": mlp.BATCH_SIZE,
                "initialization_seeds": mlp.SEEDS, "penalties": mlp.PENALTIES,
                "epochs": mlp.EPOCHS, "early_stopping": False},
    }
    split_diagnostic(data, features[EMBEDDINGS], target, parents, results)
    per_parent_ranks = compare_rankings(data, predictions, per_parent, results)
    compare_mae(per_parent, results)
    metrics = {"mae": per_parent, "spearman": per_parent_ranks}
    for filename, pairs in [("mlp_paired_comparisons.csv", MLP_PAIRS),
                            ("ablation_comparisons.csv", ABLATION_PAIRS)]:
        contrasts = [{"metric": metric, **row} for metric, values in metrics.items()
                     for row in paired_intervals(values, pairs)]
        pd.DataFrame(contrasts).to_csv(results / filename, index=False)
    (results / "settings.json").write_text(json.dumps(config, indent=2) + "\n")


def compare_rankings(data, predictions, per_parent, results):
    eligible = [group.index.to_numpy() for _, group in data.groupby("parent")
                if len(group) >= MIN_RANK_VARIANTS and group.fitness.nunique() > 1]
    target = data.fitness.to_numpy()
    reference = per_parent[DESCRIPTORS]
    rows, per_parent_ranks = [], {}
    for name, predicted in predictions.items():
        scores = pd.Series([spearman(target[ix], predicted[ix]) for ix in eligible], dtype=float)
        per_parent_ranks[name] = scores
        rows.append({
            "model": name,
            "eligible_homologs": len(eligible),
            "defined_correlations": int(scores.notna().sum()),
            "mean_within_homolog_spearman": scores.mean(),
            "median_within_homolog_spearman": scores.median(),
            "homolog_mae_difference_vs_descriptors": (per_parent[name] - reference).mean(),
        })
    table = pd.DataFrame(rows)
    table.to_csv(results / "within_homolog_ranking.csv", index=False)
    print(table.to_string(index=False))
    return per_parent_ranks


def compare_mae(per_parent, results):
    esm35, carp38 = EXTRA_EMBEDDINGS
    pairs = [(name, DESCRIPTORS) for name in [EMBEDDINGS, esm35, carp38]]
    pairs.extend([(esm35, EMBEDDINGS), (carp38, esm35)])
    table = pd.DataFrame(paired_intervals(per_parent, pairs)).drop(columns="paired_parents")
    table.to_csv(results / "pairwise_homolog_mae.csv", index=False)


def paired_intervals(values, pairs):
    rows = []
    for model, reference in pairs:
        paired = (values[model] - values[reference]).dropna().to_numpy()
        n = len(paired)
        delta = low = high = np.nan
        if n:
            samples = np.random.default_rng(42).integers(n, size=(10_000, n))
            low, high = np.quantile(paired[samples].mean(axis=1), [.025, .975])
            delta = paired.mean()
        rows.append({"model": model, "reference": reference, "delta": delta,
                     "conditional_interval_low": low, "conditional_interval_high": high,
                     "paired_parents": n})
    return rows


def split_diagnostic(data, features, target, parents, results):
    rows = []
    for name in ["group_fold", "random_fold"]:
        predicted = np.full(len(data), np.nan)
        for fold in range(1, 6):
            train = np.flatnonzero(data[name].ne(fold))
            test = np.flatnonzero(data[name].eq(fold))
            assert set(data.sequence.iloc[train]).isdisjoint(data.sequence.iloc[test])
            predicted[test] = ridge_predict(features, target, train, test, DIAGNOSTIC_ALPHA)
        assert np.isfinite(predicted).all()
        error = np.abs(predicted - target)
        rows.append({"split": name, "homolog_mae": homolog_errors(error, parents).mean(),
                     "variant_mae": error.mean()})
    table = pd.DataFrame(rows)
    table.to_csv(results / "split_diagnostic.csv", index=False)
    split_comparison(table, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    evaluate(args.work, args.results)
