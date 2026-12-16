"""Extract frozen last-layer residue means from the published CARP 38M model."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sequence_models.collaters import SimpleCollater
from sequence_models.constants import PROTEIN_ALPHABET
from sequence_models.pretrained import load_carp

from embedding_cache import cached, metadata, resume, save

RECORD = "https://doi.org/10.5281/zenodo.6564798"
CHECKPOINT_MD5 = "a5fdc095531e3742d1484d508b9c7c3c"


def main(work, checkpoint, batch_size, threads, device):
    torch.set_num_threads(threads)
    with checkpoint.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != CHECKPOINT_MD5:
            raise ValueError("CARP checkpoint does not match the published checksum.")
    cohort = work / "cohort.csv"
    sequences = pd.read_csv(cohort, usecols=["sequence"]).sequence
    output = work / "embeddings_carp38.npz"
    details = metadata(cohort, "carp_38M", RECORD, device, torch.__version__, batch_size)
    if cached(output, details, (len(sequences), 1024)):
        print(f"Reusing {output.name}", flush=True)
        return
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["d_model"] == 1024
    model = load_carp(state).to(device).eval()
    collate = SimpleCollater(PROTEIN_ALPHABET, pad=True)
    order = np.argsort(sequences.str.len().to_numpy(), kind="stable")
    partial = output.with_suffix(".partial.npz")
    values, cursor = resume(partial, details, (len(sequences), 1024))
    with torch.inference_mode():
        for start in range(cursor, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = sequences.iloc[indices]
            tokens, = collate([(seq,) for seq in batch])
            mask = tokens.ne(model.pad_idx).unsqueeze(-1)
            if mask.sum(dim=(1, 2)).tolist() != batch.str.len().tolist():
                raise ValueError("CARP residue/token count mismatch.")
            reprs = model(tokens.to(device))["representations"]
            hidden, = reprs.values()
            mask = mask.to(device)
            values[indices] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
            done = start + len(indices)
            if done % (batch_size * 10) == 0:
                save(partial, values, {**details, "cursor": done})
                print(f"{done}/{len(sequences)}", flush=True)
    save(output, values, details)
    partial.unlink(missing_ok=True)
    print("Saved embeddings", values.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    main(args.work, args.checkpoint, args.batch_size, args.threads, args.device)
