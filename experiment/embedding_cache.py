"""Keep completed embedding runs reusable across restarts."""

import hashlib

import numpy as np


def metadata(cohort, model, revision, device, torch_version, batch_size):
    return {
        "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "model": model,
        "revision": revision,
        "device": device,
        "torch_version": str(torch_version),
        "batch_size": batch_size,
        "pooling": "last_layer_residue_mean_v1",
    }


def cached(path, expected, shape):
    if not path.is_file():
        return False
    with np.load(path) as archive:
        return (all(key in archive and archive[key].item() == value
                    for key, value in expected.items())
                and archive["values"].shape == shape
                and np.isfinite(archive["values"]).all())


def resume(path, details, shape):
    if cached(path, details, shape):
        with np.load(path) as archive:
            cursor = int(archive["cursor"].item())
            if 0 <= cursor <= shape[0]:
                return archive["values"], cursor
    return np.zeros(shape, dtype=np.float32), 0


def save(path, values, details):
    if not np.isfinite(values).all():
        raise ValueError("Embedding output contains non-finite values.")
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez(file, values=values, **details)
    temporary.replace(path)
