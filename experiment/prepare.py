"""Build the no-antibiotic analysis cohort and freeze its folds."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

SOURCE_SHA256 = "15c8729b371f33171b726ff7e4cad3fd942b0781d7d36295cc5fbf565aa931a6"
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def parent_sequences(archive):
    records = {}
    for entry in re.split(r"^>", archive.read("DHFR.proteins").decode(), flags=re.M)[1:]:
        header, *lines = entry.splitlines()
        accession = header.split()[0].split(".")[0]
        sequence = "".join(lines).removeprefix("M")
        records.setdefault(accession, set()).add(sequence)
    return {key: next(iter(seqs)) for key, seqs in records.items() if len(seqs) == 1}


def prepare(source, work, results):
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Unexpected source archive checksum.")

    with zipfile.ZipFile(source) as archive:
        parents = parent_sequences(archive)
        with archive.open("mutIDinfo15.csv") as file:
            data = pd.read_csv(io.TextIOWrapper(file), usecols=[
                "mutID", "IDalign", "seq", "mutations", "numprunedBCs", "fitD05D03",
            ]).rename(columns={
                "mutID": "variant", "IDalign": "parent", "seq": "sequence",
                "numprunedBCs": "barcodes", "fitD05D03": "fitness",
            })

    counts = {"source_rows": len(data)}
    data = data.loc[data.mutations.between(1, 5)].copy()
    counts["one_to_five_reported_mutations"] = len(data)
    data = data.loc[data.barcodes.ge(1) & np.isfinite(data.fitness)].copy()
    counts["finite_fitness_and_at_least_one_qc_barcode"] = len(data)
    counts["also_at_least_five_qc_barcodes"] = int(data.barcodes.ge(5).sum())
    data["parent_sequence"] = data.parent.map(parents)
    data = data.dropna(subset=["variant", "sequence", "parent_sequence"]).copy()
    counts["matched_unambiguous_parent_and_sequence"] = len(data)

    def verified_substitutions(row):
        parent, variant = row.parent_sequence, row.sequence
        return (len(parent) == len(variant) and len(parent) > 0
                and set(parent + variant) <= AMINO_ACIDS
                and sum(a != b for a, b in zip(parent, variant)) == row.mutations)

    data = data.loc[data.apply(verified_substitutions, axis=1)].drop_duplicates().copy()
    counts["verified_substitution_only_records_after_exact_deduplication"] = len(data)
    # A conflicting record does not give an unambiguous unit or fitness target.
    data = data.loc[~data.sequence.duplicated(keep=False) & ~data.variant.duplicated(keep=False)]
    data = data.sort_values("variant").reset_index(drop=True)
    counts["final_rows"] = len(data)
    counts["final_parents"] = int(data.parent.nunique())
    counts["final_parents_with_multiple_variants"] = int(data.groupby("parent").size().gt(1).sum())
    counts["final_at_least_two_qc_barcodes"] = int(data.barcodes.ge(2).sum())

    # Accession aliases with the same protein sequence share an outer/inner group.
    data["group"] = data.parent_sequence.map(lambda seq: hashlib.sha256(seq.encode()).hexdigest())
    counts["final_unique_parent_sequences"] = int(data.group.nunique())
    assign_folds(data)

    work.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    data.to_csv(work / "cohort.csv", index=False)
    # A deterministic row index is sufficient to join to the regenerated cohort.
    data[["group_fold", "random_fold"]].rename_axis("row").to_csv(results / "folds.csv")
    profile = data.groupby("group_fold").agg(variants=("variant", "size"),
                                            parents=("parent", "nunique"),
                                            parent_sequences=("group", "nunique"))
    profile.to_csv(results / "fold_sizes.csv")
    (results / "audit_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    print(profile.to_string())


def assign_folds(data):
    """Keep all variants of the same parent sequence together in the grouped split."""
    for name, splits in [
        ("group_fold", GroupKFold(5).split(data, groups=data.group)),
        ("random_fold", KFold(5, shuffle=True, random_state=42).split(data)),
    ]:
        data[name] = 0
        for fold, (train, test) in enumerate(splits, 1):
            assert set(data.sequence.iloc[train]).isdisjoint(data.sequence.iloc[test])
            if name == "group_fold":
                for column in ["parent", "group"]:
                    assert set(data[column].iloc[train]).isdisjoint(data[column].iloc[test])
            assert data.loc[test, name].eq(0).all()
            data.loc[test, name] = fold
        assert data[name].between(1, 5).all()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.work, args.results)
