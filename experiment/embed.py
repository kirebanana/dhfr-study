"""Extract frozen residue-mean embeddings for the measured cohort."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import EsmModel, EsmTokenizer

from embedding_cache import cached, metadata, resume, save

MODEL = "facebook/esm2_t6_8M_UR50D"
REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
WEIGHTS_SHA256 = "24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189"
ESM_CHECKPOINTS = {
    "8m": (MODEL, REVISION, WEIGHTS_SHA256, "embeddings.npz"),
    "35m": ("facebook/esm2_t12_35M_UR50D", "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
            "e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0",
            "embeddings_esm35.npz"),
}


def embed(work, checkpoint, batch_size, size, device, parent=False):
    torch.set_num_threads(4)
    cohort = work / "cohort.csv"
    column = "parent_sequence" if parent else "sequence"
    sequences = pd.read_csv(cohort, usecols=[column])[column]
    model_id, revision, weights_sha256, output = ESM_CHECKPOINTS[size]
    source = checkpoint or model_id
    if checkpoint:
        with (Path(checkpoint) / "model.safetensors").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != weights_sha256:
                raise ValueError("The local checkpoint does not match the pinned ESM-2 weights.")
    details = metadata(cohort, model_id, revision, device, torch.__version__, batch_size)
    unique_sequences = sequences
    if parent:
        output = f"{Path(output).stem}_parent.npz"
        details["sequence_source"] = column
        unique_sequences = sequences.drop_duplicates(ignore_index=True)
    output_path = work / output
    width = {"8m": 320, "35m": 480}[size]
    if cached(output_path, details, (len(sequences), width)):
        print(f"Reusing {output_path.name}", flush=True)
        return
    tokenizer = EsmTokenizer.from_pretrained(source, revision=revision)
    model = EsmModel.from_pretrained(source, revision=revision, use_safetensors=True,
                                     add_pooling_layer=False).to(device).eval()
    assert model.config.hidden_size == width
    partial = output_path.with_suffix(".partial.npz")
    embeddings, cursor = resume(partial, details, (len(unique_sequences), width))
    order = np.argsort(unique_sequences.str.len().to_numpy(), kind="stable")
    with torch.inference_mode():
        for start in range(cursor, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch_sequences = unique_sequences.iloc[indices].tolist()
            batch = tokenizer(batch_sequences, padding=True, return_tensors="pt",
                              return_special_tokens_mask=True)
            special = batch.pop("special_tokens_mask")
            mask = (batch["attention_mask"].bool() & ~special.bool()).unsqueeze(-1)
            if mask.sum(dim=(1, 2)).tolist() != [len(seq) for seq in batch_sequences]:
                raise ValueError("Residue/token count mismatch.")
            hidden = model(**batch.to(device)).last_hidden_state
            mask = mask.to(device)
            embeddings[indices] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
            done = start + len(indices)
            if done % (batch_size * 10) == 0:
                save(partial, embeddings, {**details, "cursor": done})
                print(f"{done}/{len(unique_sequences)}", flush=True)
    if parent:
        lookup = {seq: index for index, seq in enumerate(unique_sequences)}
        embeddings = embeddings[sequences.map(lookup).to_numpy()]
    save(output_path, embeddings, details)
    partial.unlink(missing_ok=True)
    print("Saved embeddings", embeddings.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", choices=ESM_CHECKPOINTS, default="8m")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--parent", action="store_true", help="Embed the parent sequence for each row")
    args = parser.parse_args()
    embed(args.work, args.checkpoint, args.batch_size, args.size, args.device, args.parent)
